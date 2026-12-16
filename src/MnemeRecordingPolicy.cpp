#include "mneme/MnemeRecordingPolicy.hpp"
#include "mneme/MnemeConfig.hpp"

#include <algorithm>
#include <climits>
#include <stdexcept>

#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>

extern "C" bool mneme_recording_enabled() {
  return mneme::RecordingPolicy::get().isRecordingEnabledForCurrentRank();
}

namespace mneme {
namespace {

[[noreturn]] void invalid(const std::string &Path, const std::string &Message) {
  throw std::runtime_error("Invalid recording filter " + Path + ": " + Message);
}

llvm::json::Value parseJSON(const std::string &Text) {
  auto Parsed = llvm::json::parse(Text);
  if (!Parsed)
    invalid("document", llvm::toString(Parsed.takeError()));
  return std::move(*Parsed);
}

const llvm::json::Object &object(const llvm::json::Value &Value,
                                 const std::string &Path) {
  auto *Object = Value.getAsObject();
  if (!Object)
    invalid(Path, "expected a mapping");
  return *Object;
}

void keys(const llvm::json::Object &Object, const std::string &Path,
          std::initializer_list<llvm::StringRef> Allowed) {
  for (const auto &Entry : Object) {
    llvm::StringRef Key = Entry.first;
    if (std::find(Allowed.begin(), Allowed.end(), Key) == Allowed.end())
      invalid(Path + "." + Key.str(), "unknown field");
  }
}

void counts(const llvm::json::Object &Object, const std::string &Path,
            KernelRecordingPolicy &Policy) {
  for (auto Field :
       {std::pair{"skip", &Policy.Skip}, std::pair{"every", &Policy.Every},
        std::pair{"max_records", &Policy.MaxRecords},
        std::pair{"max_records_per_instance", &Policy.MaxRecordsPerInstance}}) {

    if (const auto *Value = Object.get(Field.first)) {
      // rejects floating-point values and booleans.
      auto Number = Value->getAsUINT64();
      bool Positive = std::string(Field.first) == "every" ||
                      std::string(Field.first) == "max_records_per_instance";
      if (!Number || (Positive && *Number == 0)) {
        invalid(Path + "." + Field.first,
                Positive ? "expected a positive integer"
                         : "expected a nonnegative integer");
      }

      *Field.second = static_cast<uint64_t>(*Number);
    }
  }
}

} // namespace

RecordingPolicy RecordingPolicy::fromJSON(const std::string &Text) {
  return fromJSONValue(parseJSON(Text), config_detail::RecordingRankPolicy{});
}

RecordingPolicy RecordingPolicy::fromJSONValue(
    const llvm::json::Value &Value,
    const config_detail::RecordingRankPolicy &Ranks) {
  const auto &Root = object(Value, "document");
  keys(Root, "document", {"recording"});

  const auto *Recording = Root.get("recording");
  if (!Recording)
    invalid("recording", "required mapping is missing");

  const auto &Body = object(*Recording, "recording");
  keys(Body, "recording", {"defaults", "kernel_overrides"});

  RecordingPolicy Result;
  std::optional<bool> ConfiguredRanks;

  if (const auto *Value = Body.get("defaults")) {
    const auto &Defaults = object(*Value, "recording.defaults");
    keys(Defaults, "recording.defaults",
         {"skip", "every", "max_records", "max_records_per_instance", "ranks"});
    counts(Defaults, "recording.defaults", Result.Defaults);

    if (const auto *RankList = Defaults.get("ranks")) {
      bool Enabled = false;

      if (auto All = RankList->getAsString(); All && *All == "all") {
        Enabled = true;
      } else if (auto *List = RankList->getAsArray()) {
        int Rank = Ranks.Rank.value_or(0);

        for (const auto &Item : *List) {
          auto Number = Item.getAsUINT64();

          if (!Number || *Number > INT_MAX)
            invalid("recording.defaults.ranks",
                    "expected nonnegative integer ranks");

          Enabled |= *Number == Rank;
        }
      } else {
        invalid("recording.defaults.ranks", "expected a list of ranks or all");
      }

      ConfiguredRanks = Enabled;
    }
  }

  if (const auto *Value = Body.get("kernel_overrides")) {

    const auto *Overrides = Value->getAsArray();
    if (!Overrides)
      invalid("recording.kernel_overrides", "expected a list");

    for (size_t I = 0; I < Overrides->size(); ++I) {
      std::string Path =
          "recording.kernel_overrides[" + std::to_string(I) + "]";

      const auto &Override = object((*Overrides)[I], Path);
      if (Override.get("ranks") || Override.get("rank")) {
        invalid(Path + ".ranks",
                "rank selection is process-wide; enable the rank "
                "in recording.defaults.ranks or --record-ranks before "
                "filtering its kernels");
      }

      keys(Override, Path,
           {"match", "skip", "every", "max_records",
            "max_records_per_instance"});
      const auto *Match = Override.get("match");
      if (!Match)
        invalid(Path + ".match", "required mapping is missing");

      const auto &Matcher = object(*Match, Path + ".match");
      keys(Matcher, Path + ".match", {"demangled_regex"});
      auto Pattern = Matcher.getString("demangled_regex");
      if (!Pattern)
        invalid(Path + ".match.demangled_regex", "expected a string");

      auto Policy = Result.Defaults;
      counts(Override, Path, Policy);
      try {
        Result.Rules.push_back({std::regex(Pattern->str()), Policy});
      } catch (const std::regex_error &Error) {
        invalid(Path + ".match.demangled_regex", Error.what());
      }
    }
  }

  Result.EnabledThisRank = Ranks.isEnabled(ConfiguredRanks);
  return Result;
}

RecordingPolicy RecordingPolicy::load(const Config &Conf) {
  std::string Controls;
  for (const char *Name :
       {"MNEME_SKIP_RECORDINGS", "MNEME_MAX_RECORDINGS",
        "MNEME_MAX_RECORDINGS_PER_INSTANCE", "MNEME_RR_KERNELS"}) {
    if (std::getenv(Name)) {
      if (!Controls.empty())
        Controls += ", ";
      Controls += Name;
    }
  }

  if (Conf.RecordingFilterMode != FilterMode::Default && !Controls.empty())
    std::cerr << "[mneme] Warning: " << Controls << " are ignored in "
              << (Conf.RecordingFilterMode == FilterMode::Scoped ? "scoped"
                                                                 : "config")
              << " filter mode; they apply only in default mode.\n";

  RecordingPolicy Result;
  if (Conf.FilterConfigPath) {
    auto Buffer = llvm::MemoryBuffer::getFile(*Conf.FilterConfigPath);
    if (!Buffer)
      throw std::runtime_error("Cannot read MNEME_FILTER_CONFIG '" +
                               *Conf.FilterConfigPath +
                               "': " + Buffer.getError().message());

    Result = fromJSONValue(parseJSON((*Buffer)->getBuffer().str()),
                           Conf.getRecordingRankPolicy());
  } else if (Conf.RecordingFilterMode == FilterMode::Default &&
             !Controls.empty()) {
    llvm::json::Object Defaults;
    for (auto Field : {std::pair{"MNEME_SKIP_RECORDINGS", "skip"},
                       std::pair{"MNEME_MAX_RECORDINGS", "max_records"},
                       std::pair{"MNEME_MAX_RECORDINGS_PER_INSTANCE",
                                 "max_records_per_instance"}}) {
      if (const char *Value = std::getenv(Field.first)) {
        uint64_t Count;
        if (llvm::StringRef(Value).getAsInteger(10, Count))
          invalid(Field.first, "expected a nonnegative 64-bit integer");
        Defaults[Field.second] = Count;
      }
    }

    llvm::json::Object Recording{{"defaults", std::move(Defaults)}};
    if (const char *Pattern = std::getenv("MNEME_RR_KERNELS"))
      Recording["kernel_overrides"] = llvm::json::Array{
          llvm::json::Object{
              {"match", llvm::json::Object{{"demangled_regex", Pattern}}}},
          llvm::json::Object{
              {"match", llvm::json::Object{{"demangled_regex", ".*"}}},
              {"max_records", 0}}};

    Result =
        fromJSONValue(llvm::json::Object{{"recording", std::move(Recording)}},
                      Conf.getRecordingRankPolicy());
  } else {
    Result.EnabledThisRank = Conf.getRecordingRankPolicy().isEnabled();
  }

  // Preserve the original environment regex's support for both name forms.
  Result.MatchMangledNames = Conf.RecordingFilterMode == FilterMode::Default;
  return Result;
}

const RecordingPolicy &RecordingPolicy::get() {
  static const RecordingPolicy Policy = load(Config::get());
  return Policy;
}

RecordingPolicy RecordingPolicy::createFromEnvironment() {
  return load(Config::createFromEnvironment());
}

KernelRecordingPolicy
RecordingPolicy::resolve(const std::string &Name,
                         const std::string &MangledName) const {
  for (const auto &Rule : Rules)
    if (std::regex_search(Name, Rule.Pattern) ||
        (MatchMangledNames && !MangledName.empty() &&
         std::regex_search(MangledName, Rule.Pattern)))
      return Rule.Policy;

  return Defaults;
}

} // namespace mneme
