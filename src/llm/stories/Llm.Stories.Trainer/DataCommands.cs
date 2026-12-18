using System.Diagnostics;
using System.Globalization;
using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;

namespace Llm.Stories.Trainer;

/// <summary>The data commands: <c>make-slices</c>, <c>train-tokenizer</c> and <c>encode</c>. Each
/// returns an exit code and writes a message for every failure.</summary>
public static class DataCommands
{
   private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

   public const string DefaultTrainSource = "TinyStories-train.txt";
   public const string DefaultValidSource = "TinyStories-valid.txt";
   public const string DefaultSliceDir = "data/tinystories";
   public const string DefaultTokenizerPath = "data/stories/tokenizer.json";
   public const int DefaultVocabSize = 4096;

   public static int MakeSlices(string[] args, TextWriter output, TextWriter error)
   {
      if (!TryParse(args, ["--train-source", "--valid-source", "--out-dir", "--train-bytes", "--valid-bytes"], error, out var o))
         return 1;
      if (!TryLong(o, "--train-bytes", SliceMaker.DefaultTrainBytes, error, out var trainBytes)
         || !TryLong(o, "--valid-bytes", SliceMaker.DefaultValidBytes, error, out var validBytes))
         return 1;

      var options = new SliceOptions(
         o.GetValueOrDefault("--train-source", DefaultTrainSource),
         o.GetValueOrDefault("--valid-source", DefaultValidSource),
         o.GetValueOrDefault("--out-dir", DefaultSliceDir),
         trainBytes,
         validBytes);

      SliceReport report;
      try
      {
         report = SliceMaker.Make(options);
      }
      catch (Exception e) when (e is IOException or InvalidDataException or ArgumentException or UnauthorizedAccessException)
      {
         error.WriteLine($"make-slices failed: {e.Message}");
         return 1;
      }

      WriteSlice(output, "train", report.Train);
      WriteSlice(output, "valid", report.Valid);
      output.WriteLine(string.Create(Inv, $"duplicates removed from training (also in validation): {report.DuplicatesRemoved}"));
      output.WriteLine(string.Create(Inv, $"duplicates inside the training slice (kept): {report.DuplicatesInsideTrain}"));
      output.WriteLine(string.Create(Inv, $"peak working set: {report.PeakWorkingSetBytes / 1024.0 / 1024.0:F0} MiB"));

      switch (report.Recorded)
      {
         case RecordedComparison.Identical:
            output.WriteLine("no duplicates found: the slices are identical, byte for byte, to the ones already made by hand (hashes in story-info.md)");
            break;
         case RecordedComparison.Different:
            output.WriteLine("the hashes differ from the hand-made slices recorded in story-info.md: record the new hashes above");
            break;
      }

      return 0;
   }

   public static int TrainTokenizer(string[] args, TextWriter output, TextWriter error)
   {
      if (!TryParse(args, ["--input", "--vocab", "--out"], error, out var o))
         return 1;
      if (!TryVocab(o, error, out var vocab))
         return 1;

      var input = o.GetValueOrDefault("--input", Path.Combine(DefaultSliceDir, SliceMaker.TrainFileName(SliceMaker.DefaultTrainBytes)));
      var outPath = o.GetValueOrDefault("--out", DefaultTokenizerPath);
      if (!CheckSlice(input, error))
         return 1;

      try
      {
         var watch = Stopwatch.StartNew();
         var tokenizer = BpeTrainer.Train(StoryReader.ReadTexts(input), vocab);
         watch.Stop();
         TokenizerFile.Save(tokenizer, outPath);

         output.WriteLine($"tokenizer written to {outPath}");
         output.WriteLine(string.Create(Inv, $"vocabulary size: {tokenizer.VocabSize} (256 bytes, end token, {tokenizer.Merges.Count} merges)"));
         if (tokenizer.VocabSize < vocab)
            output.WriteLine($"fewer than the {vocab} asked for: no more pairs occur twice in the input");
         output.WriteLine($"identity: {tokenizer.Identity}");
         output.WriteLine(string.Create(Inv, $"training time: {watch.Elapsed.TotalSeconds:F1} s"));
         return 0;
      }
      catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
      {
         error.WriteLine($"train-tokenizer failed: {e.Message}");
         return 1;
      }
   }

   public static int Encode(string[] args, TextWriter output, TextWriter error)
   {
      if (!TryParse(args, ["--tokenizer", "--input", "--out"], error, out var o))
         return 1;
      if (!o.TryGetValue("--input", out var input) || !o.TryGetValue("--out", out var outPath))
      {
         error.WriteLine("encode needs --input <slice.txt> and --out <file.tokens.bin>.");
         return 1;
      }

      var tokenizerPath = o.GetValueOrDefault("--tokenizer", DefaultTokenizerPath);
      if (!File.Exists(tokenizerPath))
      {
         error.WriteLine($"Tokenizer file not found: {tokenizerPath}. Run train-tokenizer first.");
         return 1;
      }

      if (!CheckSlice(input, error))
         return 1;

      try
      {
         var tokenizer = TokenizerFile.Load(tokenizerPath);
         var watch = Stopwatch.StartNew();
         long characters = 0;
         long utf8Bytes = 0;

         IEnumerable<string> Stories()
         {
            foreach (var story in StoryReader.ReadTexts(input))
            {
               characters += story.Length;
               utf8Bytes += System.Text.Encoding.UTF8.GetByteCount(story);
               yield return story;
            }
         }

         var info = TokenFiles.Write(outPath, tokenizer, Stories());
         watch.Stop();

         // Every story carries one end token that is not text.
         var textTokens = info.Tokens - info.Stories;
         output.WriteLine($"tokens written to {outPath} (side file {TokenFiles.SidePath(outPath)})");
         output.WriteLine($"tokenizer identity: {info.TokenizerIdentity}");
         output.WriteLine(string.Create(Inv, $"stories: {info.Stories}, tokens: {info.Tokens} (including {info.Stories} end tokens)"));
         output.WriteLine(string.Create(Inv, $"characters per token: {(double)characters / textTokens:F3}"));
         output.WriteLine(string.Create(Inv, $"bytes per token: {(double)utf8Bytes / textTokens:F3}"));
         output.WriteLine(string.Create(Inv, $"encoding time: {watch.Elapsed.TotalSeconds:F1} s"));
         return 0;
      }
      catch (Exception e) when (e is IOException or InvalidDataException or ArgumentException or UnauthorizedAccessException)
      {
         error.WriteLine($"encode failed: {e.Message}");
         return 1;
      }
   }

   private static void WriteSlice(TextWriter output, string name, SliceFileReport file)
   {
      output.WriteLine(string.Create(Inv, $"{name}: {file.Path}"));
      output.WriteLine(string.Create(Inv, $"  {file.Bytes:N0} bytes, {file.Stories:N0} stories, sha256 {file.Sha256}"));
      if (!file.ReachedLimit)
         output.WriteLine("  the source ended before the byte limit was reached");
   }

   private static bool CheckSlice(string path, TextWriter error)
   {
      if (!File.Exists(path))
      {
         error.WriteLine($"Input not found: {path}. Run make-slices first.");
         return false;
      }

      if (new FileInfo(path).Length == 0)
      {
         error.WriteLine($"Input is empty: {path}.");
         return false;
      }

      return true;
   }

   private static bool TryVocab(Dictionary<string, string> o, TextWriter error, out int vocab)
   {
      vocab = DefaultVocabSize;
      if (o.TryGetValue("--vocab", out var text)
         && (!int.TryParse(text, NumberStyles.None, Inv, out vocab) || vocab < BpeTokenizer.FirstMergeId + 1 || vocab > TokenFiles.MaxVocabSize))
      {
         error.WriteLine($"--vocab must be a whole number from {BpeTokenizer.FirstMergeId + 1} to {TokenFiles.MaxVocabSize}.");
         return false;
      }

      return true;
   }

   private static bool TryLong(Dictionary<string, string> o, string name, long fallback, TextWriter error, out long value)
   {
      value = fallback;
      if (o.TryGetValue(name, out var text) && (!long.TryParse(text, NumberStyles.None, Inv, out value) || value < 1))
      {
         error.WriteLine($"{name} must be a whole number of at least 1.");
         return false;
      }

      return true;
   }

   /// <summary>Reads <c>--name value</c> pairs. Unknown names, a missing value or a repeated name fail.</summary>
   internal static bool TryParse(string[] args, string[] allowed, TextWriter error, out Dictionary<string, string> options)
   {
      options = [];
      for (var i = 1; i < args.Length; i++)
      {
         var name = args[i];
         if (!allowed.Contains(name))
         {
            error.WriteLine($"Unknown option '{name}' for {args[0]}. Allowed: {string.Join(", ", allowed)}.");
            return false;
         }

         if (i + 1 >= args.Length)
         {
            error.WriteLine($"{name} needs a value.");
            return false;
         }

         if (!options.TryAdd(name, args[++i]))
         {
            error.WriteLine($"{name} was given twice.");
            return false;
         }
      }

      return true;
   }
}
