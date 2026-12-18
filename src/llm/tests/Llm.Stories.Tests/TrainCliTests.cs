using Llm.Stories.Core.Analysis;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;

namespace Llm.Stories.Tests;

public class TrainCliTests : IDisposable
{
   private readonly TrainingFixture _fixture = new();
   private readonly string _tokenizerPath;

   public TrainCliTests()
   {
      _tokenizerPath = _fixture.Path_("tokenizer.json");
      TokenizerFile.Save(_fixture.Tokenizer, _tokenizerPath);
   }

   public void Dispose() => _fixture.Dispose();

   /// <summary>The tiny-model command line; options in <paramref name="extra"/> replace the defaults of the same name.</summary>
   private string[] TinyTrain(params string[] extra)
   {
      var defaults = new List<(string Name, string? Value)>
      {
         ("--tokenizer", _tokenizerPath), ("--train-tokens", _fixture.TrainPath), ("--valid-tokens", _fixture.ValidPath),
         ("--blocks", "1"), ("--d-model", "16"), ("--heads", "2"), ("--ff", "32"), ("--context", "8"),
         ("--out", _fixture.Path_("cli.bin")), ("--checkpoint", _fixture.Path_("cli.ckpt")), ("--log-csv", _fixture.Path_("cli.csv")),
         ("--batch", "4"), ("--eval-windows", "8"), ("--managed", null),
      };

      var given = new List<(string Name, string? Value)>();
      for (var i = 0; i < extra.Length; i++)
      {
         var isFlag = extra[i] is "--resume" or "--managed" || i + 1 >= extra.Length;
         given.Add((extra[i], isFlag ? null : extra[++i]));
      }

      var names = given.Select(g => g.Name).ToHashSet();
      var all = defaults.Where(d => !names.Contains(d.Name)).Concat(given);
      return ["train", .. all.SelectMany(p => p.Value is null ? new[] { p.Name } : [p.Name, p.Value])];
   }

   [Fact]
   public void ATinyRunSucceedsAndReportsEverythingTheCaseAsks()
   {
      var (code, output, error) = ScaffoldTests.Run(TinyTrain("--steps", "30", "--log-every", "10", "--eval-every", "10", "--lr", "0.01", "--seed", "3"));

      Assert.True(code == 0, error);
      Assert.Contains("model: 1 blocks", output);
      Assert.Contains("parameters", output);
      Assert.Contains("start: validation loss", output);
      Assert.Contains("uniform guess", output);
      Assert.Contains("tok/s", output);
      Assert.Contains("elapsed", output);
      Assert.Contains("peak working set", output);
      Assert.Contains("weights written to", output);
      Assert.True(File.Exists(_fixture.Path_("cli.bin")));
      Assert.True(File.Exists(_fixture.Path_("cli.ckpt")));
      Assert.True(File.Exists(_fixture.Path_("cli.csv")));
   }

   [Fact]
   public void ARunCanBeResumedFromTheCommandLine()
   {
      var straight = ScaffoldTests.Run(TinyTrain("--steps", "20", "--lr", "0.01", "--out", _fixture.Path_("s.bin"), "--checkpoint", _fixture.Path_("s.ckpt")));
      Assert.Equal(0, straight.Code);

      // Stop early with the time limit, then resume with the same command line.
      var part = ScaffoldTests.Run(TinyTrain("--steps", "20", "--lr", "0.01", "--max-minutes", "0.0000001", "--out", _fixture.Path_("r.bin"), "--checkpoint", _fixture.Path_("r.ckpt")));
      Assert.Equal(0, part.Code);
      Assert.Contains("--resume", part.Output);
      Assert.False(File.Exists(_fixture.Path_("r.bin")));

      var rest = ScaffoldTests.Run(TinyTrain("--steps", "20", "--lr", "0.01", "--resume", "--out", _fixture.Path_("r.bin"), "--checkpoint", _fixture.Path_("r.ckpt")));
      Assert.Equal(0, rest.Code);
      Assert.Contains("resuming from step", rest.Output);
      Assert.Equal(File.ReadAllBytes(_fixture.Path_("s.bin")), File.ReadAllBytes(_fixture.Path_("r.bin")));
   }

   [Fact]
   public void EveryInvalidArgumentIsNamedTogether()
   {
      var (code, _, error) = ScaffoldTests.Run(TinyTrain("--steps", "0", "--lr", "-1", "--beta1", "2", "--eval-windows", "abc", "--heads", "5", "--seed", "x"));

      Assert.NotEqual(0, code);
      foreach (var expected in new[] { "steps", "learning rate", "beta1", "--eval-windows", "divisible", "--seed" })
         Assert.Contains(expected, error);
   }

   [Theory]
   [InlineData("--bogus", "1")]
   [InlineData("--steps")]
   public void UnknownOptionsAndMissingValuesAreRefused(params string[] extra)
   {
      var (code, _, error) = ScaffoldTests.Run(TinyTrain(extra));
      Assert.NotEqual(0, code);
      Assert.False(string.IsNullOrWhiteSpace(error));
   }

   [Fact]
   public void MissingFilesAreNamed()
   {
      var (code, _, error) = ScaffoldTests.Run("train", "--tokenizer", _fixture.Path_("nope.json"), "--train-tokens", _fixture.Path_("nope.bin"), "--valid-tokens", _fixture.ValidPath);
      Assert.NotEqual(0, code);
      Assert.Contains("--tokenizer", error);
      Assert.Contains("--train-tokens", error);
      Assert.DoesNotContain("--valid-tokens", error);
   }

   [Fact]
   public void ATokenizerThatDoesNotMatchTheTokenFilesIsRefused()
   {
      var other = BpeTrainer.Train(["some other text with merges merges merges merges"], 300);
      var otherPath = _fixture.Path_("other.json");
      TokenizerFile.Save(other, otherPath);

      var args = TinyTrain().ToList();
      args[args.IndexOf("--tokenizer") + 1] = otherPath;
      var (code, _, error) = ScaffoldTests.Run([.. args, "--steps", "5"]);

      Assert.NotEqual(0, code);
      Assert.Contains("tokenizer", error);
      Assert.False(File.Exists(_fixture.Path_("cli.bin")));
   }

   [Fact]
   public void AConfigVocabularyThatIsNotTheTokenizersIsRefused()
   {
      var (code, _, error) = ScaffoldTests.Run(TinyTrain("--vocab", "500", "--steps", "5"));
      Assert.NotEqual(0, code);
      Assert.Contains("vocabulary", error);
   }

   [Fact]
   public void ResumeWithoutACheckpointAndWithAChangedSeedAreRefused()
   {
      var missing = ScaffoldTests.Run(TinyTrain("--steps", "5", "--resume"));
      Assert.NotEqual(0, missing.Code);
      Assert.Contains("Checkpoint not found", missing.Error);

      Assert.Equal(0, ScaffoldTests.Run(TinyTrain("--steps", "10", "--lr", "0.01", "--seed", "1")).Code);
      var changed = ScaffoldTests.Run(TinyTrain("--steps", "10", "--lr", "0.01", "--seed", "2", "--resume"));
      Assert.NotEqual(0, changed.Code);
      Assert.Contains("seed", changed.Error);
   }

   [Fact]
   public void GenerateIsDeterministicAndRefusesTheWrongTokenizer()
   {
      Assert.Equal(0, ScaffoldTests.Run(TinyTrain("--steps", "10", "--lr", "0.01")).Code);

      string[] args = ["generate", "--weights", _fixture.Path_("cli.bin"), "--tokenizer", _tokenizerPath, "--prompt", "the cat", "--seed", "4", "--max-tokens", "30", "--managed"];
      var first = ScaffoldTests.Run(args);
      var second = ScaffoldTests.Run(args);

      Assert.Equal(0, first.Code);
      Assert.StartsWith("the cat", first.Output);
      Assert.Contains("tokens; stopped by", first.Output);
      Assert.Equal(first.Output, second.Output);

      var other = BpeTrainer.Train(["another tokenizer entirely entirely entirely"], 300);
      var otherPath = _fixture.Path_("other-gen.json");
      TokenizerFile.Save(other, otherPath);
      var wrong = ScaffoldTests.Run("generate", "--weights", _fixture.Path_("cli.bin"), "--tokenizer", otherPath, "--prompt", "x");
      Assert.NotEqual(0, wrong.Code);
      Assert.Contains("tokenizer", wrong.Error);
   }

   [Fact]
   public void GenerateNamesEveryBadArgument()
   {
      var (code, _, error) = ScaffoldTests.Run("generate", "--weights", _fixture.Path_("none.bin"), "--tokenizer", _tokenizerPath, "--temperature", "0", "--top-k", "-3", "--max-tokens", "0");
      Assert.NotEqual(0, code);
      foreach (var expected in new[] { "--prompt", "temperature", "top-k", "max tokens", "--weights" })
         Assert.Contains(expected, error);
   }

   [Fact]
   public void UsageListsTheNewCommands()
   {
      var (code, output, _) = ScaffoldTests.Run();
      Assert.Equal(0, code);
      foreach (var command in new[] { "  train ", "  generate ", "  copy-check ", "--resume", "--managed" })
         Assert.Contains(command, output);
   }
}

public class CopyCheckTests : IDisposable
{
   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-copy-" + Guid.NewGuid().ToString("N"));

   private const string Slice = "Once upon a time, there was a little girl named Lily. She loved to play with her dog. One day the dog ran away and Lily was sad. Then a bird told her where to look.";

   public CopyCheckTests() => Directory.CreateDirectory(_dir);

   public void Dispose() => Directory.Delete(_dir, recursive: true);

   [Fact]
   public void ACopiedPassageIsFoundWithTheRightLength()
   {
      var copied = Slice.Substring(20, 70);
      var result = CopyCheck.Run("zzz " + copied + " qqq", Slice);

      Assert.Equal(70, result.LongestPassage);
      Assert.Equal(copied, result.LongestPassageText);
      Assert.True(result.MatchingWindows >= 31);   // 70 - 40 + 1 windows lie inside the copy
   }

   [Fact]
   public void AnUnrelatedTextReportsZero()
   {
      var result = CopyCheck.Run("A completely different story about a robot who painted the moon blue.", Slice);

      Assert.Equal(0, result.MatchingWindows);
      Assert.Equal(0, result.LongestPassage);
      Assert.True(result.Windows > 0);
   }

   [Fact]
   public void ATextShorterThanTheWindowHasNoWindows()
   {
      var result = CopyCheck.Run("short", Slice);
      Assert.Equal(0, result.Windows);
      Assert.Equal(0, result.MatchingWindows);
   }

   [Fact]
   public void TheLongestPassageIsFoundEvenWhenAWindowOccursSeveralTimes()
   {
      const string repeated = "the cat sat on the mat and the cat sat on the mat and the cat sat on the hat. ";
      var result = CopyCheck.Run("xx the cat sat on the mat and the cat sat on the hat. yy", repeated + repeated, windowChars: 10);

      // The shared passage is the text without its "xx" and "yy" ends; the windows of 10 characters each occur
      // several times in the slice, and the longest extension is the one that matches the whole passage.
      Assert.Equal(" the cat sat on the mat and the cat sat on the hat. ".Length, result.LongestPassage);
   }

   [Fact]
   public void TheWindowSizeCanBeChangedAndMustBePositive()
   {
      Assert.Equal(1, CopyCheck.Run("Lily", Slice, windowChars: 4).MatchingWindows);
      Assert.Throws<ArgumentOutOfRangeException>(() => CopyCheck.Run("x", Slice, 0));
   }

   [Fact]
   public void TheCommandReportsTheNumbers()
   {
      var slicePath = Path.Combine(_dir, "slice.txt");
      File.WriteAllText(slicePath, Slice);

      var (code, output, error) = ScaffoldTests.Run("copy-check", "--text", "Lily said: " + Slice.Substring(0, 60), "--slice", slicePath);

      Assert.True(code == 0, error);
      Assert.Contains("windows found in the slice", output);
      Assert.Contains("longest copied passage: 60 characters", output);

      var textFile = Path.Combine(_dir, "t.txt");
      File.WriteAllText(textFile, "Nothing in common with anything here at all, honestly, none whatsoever.");
      var none = ScaffoldTests.Run("copy-check", "--text-file", textFile, "--slice", slicePath);
      Assert.Contains("windows found in the slice: 0 of", none.Output);
   }

   [Fact]
   public void TheCommandRefusesBadArguments()
   {
      var slicePath = Path.Combine(_dir, "slice.txt");
      File.WriteAllText(slicePath, Slice);

      Assert.NotEqual(0, ScaffoldTests.Run("copy-check", "--slice", slicePath).Code);                                         // no text
      Assert.NotEqual(0, ScaffoldTests.Run("copy-check", "--text", "x", "--text-file", "y", "--slice", slicePath).Code);      // both
      Assert.NotEqual(0, ScaffoldTests.Run("copy-check", "--text", "x", "--slice", Path.Combine(_dir, "no.txt")).Code);        // no slice
      Assert.NotEqual(0, ScaffoldTests.Run("copy-check", "--text", "x", "--slice", slicePath, "--window", "0").Code);
   }
}
