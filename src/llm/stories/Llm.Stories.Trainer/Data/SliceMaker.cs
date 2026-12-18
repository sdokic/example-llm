using System.Diagnostics;
using System.Security.Cryptography;

namespace Llm.Stories.Trainer.Data;

public sealed record SliceOptions(
   string TrainSource,
   string ValidSource,
   string OutDir,
   long TrainBytes = 20_000_000,
   long ValidBytes = 2_000_000);

public sealed record SliceFileReport(string Path, long Bytes, int Stories, string Sha256, bool ReachedLimit);

public enum RecordedComparison
{
   /// <summary>Other byte limits than the ones the recorded slices were made with.</summary>
   NotApplicable,
   Identical,
   Different,
}

public sealed record SliceReport(
   SliceFileReport Train,
   SliceFileReport Valid,
   int DuplicatesRemoved,
   int DuplicatesInsideTrain,
   long PeakWorkingSetBytes,
   RecordedComparison Recorded);

/// <summary>Writes the training and validation slices. A story is the lines up to and including a
/// line that equals the separator, and a story is never split: copying stops after the first story
/// that reaches the byte limit. The validation slice is made first and its story hashes are kept;
/// a training story with the same hash is skipped, so training never contains a validation story.
/// Duplicates inside the training slice are only counted.</summary>
public static class SliceMaker
{
   public const long DefaultTrainBytes = 20_000_000;
   public const long DefaultValidBytes = 2_000_000;

   // Hashes of the slices first made by hand (see story-info.md). A run with the default limits and
   // no duplicates must reproduce them byte for byte.
   public const string RecordedTrainSha256 = "50329eb7424c1248277134dfdadc8d0d8b81ae94d5c744b3bf6d07fa05908ee5";
   public const string RecordedValidSha256 = "31b7e889de036f09b106191e85648d96eb7349b9133f3dc4ec43eb6ec8c1eaa0";

   public static string TrainFileName(long bytes) => $"train-{Label(bytes)}.txt";

   public static string ValidFileName(long bytes) => $"valid-{Label(bytes)}.txt";

   public static SliceReport Make(SliceOptions options)
   {
      ArgumentNullException.ThrowIfNull(options);
      if (options.TrainBytes < 1 || options.ValidBytes < 1)
         throw new ArgumentOutOfRangeException(nameof(options), "Byte limits must be at least 1.");
      if (!File.Exists(options.TrainSource))
         throw new FileNotFoundException($"Training source not found: {options.TrainSource}", options.TrainSource);
      if (!File.Exists(options.ValidSource))
         throw new FileNotFoundException($"Validation source not found: {options.ValidSource}", options.ValidSource);

      Directory.CreateDirectory(options.OutDir);
      var validPath = Path.Combine(options.OutDir, ValidFileName(options.ValidBytes));
      var trainPath = Path.Combine(options.OutDir, TrainFileName(options.TrainBytes));

      var validHashes = new HashSet<string>(StringComparer.Ordinal);
      var valid = Copy(options.ValidSource, validPath, options.ValidBytes, validHashes, skipHashes: null, out _, out _);

      var trainHashes = new HashSet<string>(StringComparer.Ordinal);
      var train = Copy(options.TrainSource, trainPath, options.TrainBytes, trainHashes, validHashes, out var removed, out var insideTrain);

      var recorded = RecordedComparison.NotApplicable;
      if (options.TrainBytes == DefaultTrainBytes && options.ValidBytes == DefaultValidBytes)
      {
         recorded = train.Sha256 == RecordedTrainSha256 && valid.Sha256 == RecordedValidSha256
            ? RecordedComparison.Identical
            : RecordedComparison.Different;
      }

      return new SliceReport(train, valid, removed, insideTrain, Process.GetCurrentProcess().PeakWorkingSet64, recorded);
   }

   private static SliceFileReport Copy(string source, string target, long limit, HashSet<string> keptHashes,
      HashSet<string>? skipHashes, out int removed, out int duplicatesInside)
   {
      removed = 0;
      duplicatesInside = 0;
      long bytes = 0;
      var stories = 0;
      var reached = false;

      using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
      using (var output = new FileStream(target, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
      {
         foreach (var block in StoryReader.Read(source))
         {
            if (!block.HasSeparator)
               break; // an unfinished last story is never copied

            var storyHash = Convert.ToHexStringLower(SHA256.HashData(block.Body));
            if (skipHashes is not null && skipHashes.Contains(storyHash))
            {
               removed++;
               continue;
            }

            if (!keptHashes.Add(storyHash))
               duplicatesInside++;

            output.Write(block.Raw);
            hash.AppendData(block.Raw);
            bytes += block.Raw.Length;
            stories++;

            if (bytes >= limit)
            {
               reached = true;
               break;
            }
         }
      }

      if (stories == 0)
         throw new InvalidDataException($"{source} gave no complete story (a story ends with a line that equals {StoryReader.Separator}).");

      return new SliceFileReport(target, bytes, stories, Convert.ToHexStringLower(hash.GetHashAndReset()), reached);
   }

   private static string Label(long bytes) =>
      bytes % 1_000_000 == 0 ? $"{bytes / 1_000_000}mb" : $"{bytes}b";
}
