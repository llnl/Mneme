#include "MnemePurgeAutoInit.hpp"
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#ifdef MNEME_LLVM_HAS_PLUGINS_PASSPLUGIN
#include <llvm/Plugins/PassPlugin.h>
#else
#include <llvm/Passes/PassPlugin.h>
#endif

using namespace llvm;

namespace {

class PurgeAutoInitPass : public PassInfoMixin<PurgeAutoInitPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    return mneme::purgeAutoInit(M) ? PreservedAnalyses::none()
                                   : PreservedAnalyses::all();
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "MnemePurgeAutoInit", "0.1",
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name != "purge-autoinit")
                    return false;
                  MPM.addPass(PurgeAutoInitPass());
                  return true;
                });
          }};
}
