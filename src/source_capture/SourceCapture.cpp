#include "clang/AST/ASTConsumer.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Basic/TargetInfo.h"
#include "clang/Basic/Version.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendPluginRegistry.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#ifdef MNEME_LLVM_HAS_PLUGINS_PASSPLUGIN
#include "llvm/Plugins/PassPlugin.h"
#else
#include "llvm/Passes/PassPlugin.h"
#endif
#include "llvm/Support/Compression.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/VirtualFileSystem.h"

#include <map>
#include <string>

using namespace clang;

namespace {

// Clang calls the frontend consumer and the LLVM pipeline on the same
// thread. Clear the manifest even when compilation ends before codegen.
thread_local std::string Manifest;

class SourceConsumer : public ASTConsumer {
  CompilerInstance &CI;

public:
  explicit SourceConsumer(CompilerInstance &CI) : CI(CI) {}
  ~SourceConsumer() override { Manifest.clear(); }

  void HandleTranslationUnit(ASTContext &) override {
    if (CI.getDiagnostics().hasErrorOccurred())
      return;

    auto &SM = CI.getSourceManager();
    auto &FM = CI.getFileManager();
    auto Main = SM.getFileEntryRefForID(SM.getMainFileID());
    auto Cwd = CI.getVirtualFileSystem().getCurrentWorkingDirectory();
    if (!Main || !Cwd) {
      auto &Diagnostics = CI.getDiagnostics();
      Diagnostics.Report(Diagnostics.getCustomDiagID(
          DiagnosticsEngine::Error,
          "Mneme source capture requires a main file and working directory"));
      return;
    }

    // SourceManager's iteration order depends on pointer values. Keying this
    // map by path keeps the serialized file order independent of allocation order.
    std::map<llvm::StringRef, llvm::json::Object> FilesByPath;
    for (auto It = SM.fileinfo_begin(); It != SM.fileinfo_end(); ++It) {
      auto Path = It->first.getName();
      auto Buffer = It->second->getBufferOrNone(SM.getDiagnostics(), FM);
      if (!Buffer) {
        auto &Diagnostics = CI.getDiagnostics();
        Diagnostics.Report(Diagnostics.getCustomDiagID(
            DiagnosticsEngine::Error, "Mneme could not read source file '%0'"))
            << Path;
        return;
      }
      llvm::SHA256 Hash;
      Hash.update(Buffer->getBuffer());
      FilesByPath[Path] = llvm::json::Object{
          {"path", Path},
          {"size", Buffer->getBufferSize()},
          {"sha256", llvm::toHex(Hash.final(), /*LowerCase=*/true)}};
    }

    // Files found by probes such as __has_include can influence preprocessing
    // even if the compiler never reads their contents.
    llvm::SmallVector<OptionalFileEntryRef, 0> Known;
    FM.GetUniqueIDMapping(Known);
    for (auto File : Known) {
      if (!File || SM.hasFileInfo(&File->getFileEntry()))
        continue;
      auto Path = File->getName();
      FilesByPath[Path] = llvm::json::Object{{"path", Path}};
    }

    llvm::json::Array Files;
    for (auto &File : FilesByPath)
      Files.push_back(std::move(File.second));

    // Clang chooses a fresh temporary output path for each device build.
    // Including it would change the Proteus bitcode hash on every rebuild.
    CompilerInvocation Invocation(CI.getInvocation());
    Invocation.getFrontendOpts().OutputFile.clear();
    llvm::json::Array Args;
    for (auto &Arg : Invocation.getCC1CommandLine())
      Args.push_back(std::move(Arg));

    llvm::json::Object Source{{"manifest_version", 1},
                              {"main_file", Main->getName()},
                              {"cwd", *Cwd},
                              {"compiler", getClangFullVersion()},
                              {"triple", CI.getTarget().getTriple().str()},
                              {"arch", CI.getTargetOpts().CPU},
                              {"cc1", std::move(Args)},
                              {"files", std::move(Files)}};
    llvm::raw_string_ostream OS(Manifest);
    OS << llvm::json::Value(std::move(Source));
  }
};

class SourceAction : public PluginASTAction {
  std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &CI,
                                                 llvm::StringRef) override {
    // With -disable-free Clang can skip the previous consumer's destructor.
    Manifest.clear();
    if (!CI.getLangOpts().CUDAIsDevice)
      return std::make_unique<ASTConsumer>();
    return std::make_unique<SourceConsumer>(CI);
  }

  bool ParseArgs(const CompilerInstance &,
                 const std::vector<std::string> &) override {
    return true;
  }

  // The main consumer starts the LLVM pipeline in HandleTranslationUnit.
  ActionType getActionType() override { return AddBeforeMainAction; }
};

FrontendPluginRegistry::Add<SourceAction>
    Register("mneme-source", "Capture device compilation inputs for Mneme");

class SourcePass : public llvm::PassInfoMixin<SourcePass> {
public:
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &) {
    llvm::SmallVector<llvm::Function *> Kernels;
    for (auto &F : M) {
      if (F.isDeclaration())
        continue;
      if (F.getCallingConv() == llvm::CallingConv::AMDGPU_KERNEL ||
          F.getCallingConv() == llvm::CallingConv::PTX_Kernel)
        Kernels.push_back(&F);
    }

#if LLVM_VERSION_MAJOR < 20
    // Older Clang versions identify CUDA kernels only in nvvm.annotations.
    if (auto *Annotations = M.getNamedMetadata("nvvm.annotations")) {
      for (auto *Entry : Annotations->operands()) {
        if (Entry->getNumOperands() < 2)
          continue;
        auto *Kind =
            llvm::dyn_cast_or_null<llvm::MDString>(Entry->getOperand(1));
        if (!Kind || Kind->getString() != "kernel")
          continue;
        auto *Kernel = llvm::mdconst::dyn_extract_or_null<llvm::Function>(
            Entry->getOperand(0));
        if (Kernel && !Kernel->isDeclaration())
          Kernels.push_back(Kernel);
      }
    }
#endif
    if (Kernels.empty())
      return llvm::PreservedAnalyses::all();

    auto &Context = M.getContext();
    if (Manifest.empty()) {
      Context.emitError("Mneme source capture requires the frontend and LLVM "
                        "passes to run together. Disable -save-temps.");
      return llvm::PreservedAnalyses::all();
    }

    // Store either plain JSON or zlib-compressed JSON in !mneme.source.
    // Our JSON always starts with '{', which can never start a zlib stream.
    // Readers can parse the JSON directly if they see '{' as the first byte.
    // Otherwise, they must decompress the payload before parsing it.
    llvm::SmallVector<uint8_t> Compressed;
    llvm::StringRef Payload = Manifest;
    if (llvm::compression::zlib::isAvailable()) {
      llvm::compression::zlib::compress(llvm::arrayRefFromStringRef(Manifest),
                                        Compressed);
      Payload = llvm::toStringRef(Compressed);
    }

    auto *Source =
        llvm::MDNode::get(Context, llvm::MDString::get(Context, Payload));
    for (auto *Kernel : Kernels)
      Kernel->setMetadata("mneme.source", Source);
    return llvm::PreservedAnalyses::all();
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "MnemeSourceCapture", "1",
          [](llvm::PassBuilder &PB) {
            PB.registerPipelineStartEPCallback(
                [](llvm::ModulePassManager &PM, llvm::OptimizationLevel) {
                  PM.addPass(SourcePass());
                });
          }};
}
