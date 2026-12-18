using System.Security.Cryptography;
using System.Text;
using Llm.Stories.Trainer.Data;

namespace Llm.Stories.Tests;

/// <summary>Slicing and leakage on small fixture files, never on the 1.9 GB source.</summary>
public class SliceMakerTests : IDisposable
{
   private const string End = "<|endoftext|>";

   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-slices-" + Guid.NewGuid().ToString("N"));

   public SliceMakerTests() => Directory.CreateDirectory(_dir);

   public void Dispose() => Directory.Delete(_dir, recursive: true);

   private static string Story(string name, string eol = "\n") =>
      $"Story {name} first line.{eol}Second line of {name}, with some padding to make it longer.{eol}{End}{eol}";

   private string Write(string name, string content)
   {
      var path = Path.Combine(_dir, name);
      File.WriteAllBytes(path, new UTF8Encoding(false).GetBytes(content));
      return path;
   }

   private SliceOptions Options(string train, string valid, long trainBytes, long validBytes) =>
      new(train, valid, Path.Combine(_dir, "out"), trainBytes, validBytes);

   private static string Names(IEnumerable<string> names, string eol = "\n") => string.Concat(names.Select(n => Story(n, eol)));

   [Fact]
   public void CutsFallAfterASeparatorAndNoStoryIsSplit()
   {
      var storyLength = Encoding.UTF8.GetByteCount(Story("t000"));
      var train = Write("train.txt", Names(Enumerable.Range(0, 50).Select(i => $"t{i:000}")));
      var valid = Write("valid.txt", Names(Enumerable.Range(0, 10).Select(i => $"v{i:000}")));

      // A limit in the middle of the third story: the whole third story is still copied.
      var limit = storyLength * 2 + storyLength / 2;
      var report = SliceMaker.Make(Options(train, valid, limit, storyLength * 3));

      Assert.Equal(3, report.Train.Stories);
      Assert.Equal(storyLength * 3, report.Train.Bytes);
      Assert.True(report.Train.ReachedLimit);

      var text = File.ReadAllText(report.Train.Path);
      Assert.EndsWith(End + "\n", text);
      Assert.Equal(Names(["t000", "t001", "t002"]), text);
   }

   [Fact]
   public void TheByteLimitIsReachedButNotByAPartialStory()
   {
      var train = Write("train.txt", Names(Enumerable.Range(0, 50).Select(i => $"t{i:000}")));
      var valid = Write("valid.txt", Names(Enumerable.Range(0, 20).Select(i => $"v{i:000}")));
      var one = Encoding.UTF8.GetByteCount(Story("t000"));

      var report = SliceMaker.Make(Options(train, valid, 1000, 500));

      Assert.True(report.Train.Bytes >= 1000);
      Assert.True(report.Train.Bytes - one < 1000, "the last story was not needed to reach the limit");
      Assert.Equal(report.Train.Bytes, new FileInfo(report.Train.Path).Length);
      Assert.True(report.Valid.Bytes >= 500 && report.Valid.Bytes - one < 500);
   }

   [Fact]
   public void ATrainingStoryThatIsAlsoInValidationIsRemovedAndCounted()
   {
      var train = Write("train.txt", Names(["a", "b", "shared", "c", "d", "e", "f", "g"]));
      var valid = Write("valid.txt", Names(["v1", "shared", "v2"]));
      var one = Encoding.UTF8.GetByteCount(Story("a"));

      var report = SliceMaker.Make(Options(train, valid, one * 4, one * 100));

      Assert.Equal(1, report.DuplicatesRemoved);
      var text = File.ReadAllText(report.Train.Path);
      Assert.DoesNotContain("shared", text);
      // The byte target is still met: copying continued past the removed story.
      Assert.Equal(Names(["a", "b", "c", "d"]), text);
      Assert.Equal(RecordedComparison.NotApplicable, report.Recorded);
   }

   [Fact]
   public void DuplicatesInsideTrainingAreOnlyReported()
   {
      var train = Write("train.txt", Names(["a", "a", "b", "a"]));
      var valid = Write("valid.txt", Names(["v"]));

      var report = SliceMaker.Make(Options(train, valid, 1_000_000, 1_000_000));

      Assert.Equal(0, report.DuplicatesRemoved);
      Assert.Equal(2, report.DuplicatesInsideTrain);
      Assert.Equal(4, report.Train.Stories);
      Assert.False(report.Train.ReachedLimit);
   }

   [Fact]
   public void OutputHashesAreStableBetweenRunsAndMatchTheFiles()
   {
      var train = Write("train.txt", Names(Enumerable.Range(0, 30).Select(i => $"t{i}")));
      var valid = Write("valid.txt", Names(Enumerable.Range(0, 30).Select(i => $"v{i}")));

      var first = SliceMaker.Make(Options(train, valid, 700, 300));
      var second = SliceMaker.Make(Options(train, valid, 700, 300));

      Assert.Equal(first.Train.Sha256, second.Train.Sha256);
      Assert.Equal(first.Valid.Sha256, second.Valid.Sha256);
      Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(second.Train.Path))), second.Train.Sha256);
      Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(second.Valid.Path))), second.Valid.Sha256);
   }

   [Fact]
   public void WindowsLineEndingsAreHandledAndKeptByteForByte()
   {
      var source = Names(["a", "b", "c", "d"], eol: "\r\n");
      var train = Write("train.txt", source);
      var valid = Write("valid.txt", Names(["v1", "v2"], eol: "\r\n"));
      var one = Encoding.UTF8.GetByteCount(Story("a", "\r\n"));

      var report = SliceMaker.Make(Options(train, valid, one * 2, one));

      Assert.Equal(2, report.Train.Stories);
      Assert.Equal(Names(["a", "b"], "\r\n"), File.ReadAllText(report.Train.Path));
   }

   [Fact]
   public void ALastStoryWithoutASeparatorIsNeverCopied()
   {
      var train = Write("train.txt", Names(["a", "b"]) + "An unfinished story with no separator\n");
      var valid = Write("valid.txt", Names(["v"]));

      var report = SliceMaker.Make(Options(train, valid, 1_000_000, 1_000_000));

      Assert.Equal(2, report.Train.Stories);
      Assert.DoesNotContain("unfinished", File.ReadAllText(report.Train.Path));
   }

   [Fact]
   public void ASeparatorWithoutAFinalNewlineEndsTheLastStory()
   {
      var source = Names(["a"]) + $"Story b\n{End}";
      var blocks = StoryReader.Read(Write("src.txt", source)).ToList();

      Assert.Equal(2, blocks.Count);
      Assert.All(blocks, b => Assert.True(b.HasSeparator));
      Assert.Equal($"Story b\n{End}", Encoding.UTF8.GetString(blocks[1].Raw));
      Assert.Equal("Story b\n", Encoding.UTF8.GetString(blocks[1].Body));
   }

   [Fact]
   public void ALineThatOnlyContainsTheMarkerInsideTextIsNotASeparator()
   {
      var source = $"A line with {End} inside it.\n{End} but more text\nreal end\n{End}\n";
      var blocks = StoryReader.Read(Write("src.txt", source)).ToList();

      Assert.Single(blocks);
      Assert.Equal(source, Encoding.UTF8.GetString(blocks[0].Raw));
   }

   [Fact]
   public void StoriesLargerThanTheReadBufferAreKeptWhole()
   {
      var big = new string('x', 3_000_000);
      var source = $"{big}\n{End}\nsmall\n{End}\n";
      var blocks = StoryReader.Read(Write("src.txt", source)).ToList();

      Assert.Equal(2, blocks.Count);
      Assert.Equal(big.Length + 1, blocks[0].BodyLength);
      Assert.Equal(source.Length - blocks[1].Raw.Length, blocks[0].Raw.Length);
   }

   [Fact]
   public void MissingOrEmptySourcesAreErrors()
   {
      var valid = Write("valid.txt", Names(["v"]));
      var empty = Write("empty.txt", "");
      var noStory = Write("nostory.txt", "just text, no separator\n");

      Assert.Throws<FileNotFoundException>(() => SliceMaker.Make(Options(Path.Combine(_dir, "nope.txt"), valid, 100, 100)));
      Assert.Throws<FileNotFoundException>(() => SliceMaker.Make(Options(valid, Path.Combine(_dir, "nope.txt"), 100, 100)));
      Assert.Throws<InvalidDataException>(() => SliceMaker.Make(Options(empty, valid, 100, 100)));
      Assert.Throws<InvalidDataException>(() => SliceMaker.Make(Options(noStory, valid, 100, 100)));
      Assert.Throws<ArgumentOutOfRangeException>(() => SliceMaker.Make(Options(valid, valid, 0, 100)));
   }

   [Fact]
   public void SliceFileNamesFollowTheLimits()
   {
      Assert.Equal("train-20mb.txt", SliceMaker.TrainFileName(20_000_000));
      Assert.Equal("valid-2mb.txt", SliceMaker.ValidFileName(2_000_000));
      Assert.Equal("train-1500b.txt", SliceMaker.TrainFileName(1500));
   }

   [Fact]
   public void MakeSlicesCommandReportsAndReturnsZero()
   {
      var train = Write("train.txt", Names(Enumerable.Range(0, 20).Select(i => $"t{i}")));
      var valid = Write("valid.txt", Names(Enumerable.Range(0, 20).Select(i => $"v{i}")));

      var (code, output, error) = ScaffoldTests.Run("make-slices", "--train-source", train, "--valid-source", valid,
         "--out-dir", Path.Combine(_dir, "cli"), "--train-bytes", "500", "--valid-bytes", "300");

      Assert.True(code == 0, error);
      Assert.Contains("stories", output);
      Assert.Contains("sha256", output);
      Assert.Contains("duplicates removed from training", output);
      Assert.Contains("peak working set", output);
      Assert.True(File.Exists(Path.Combine(_dir, "cli", "train-500b.txt")));
   }

   [Theory]
   [InlineData("--train-bytes", "0")]
   [InlineData("--train-bytes", "abc")]
   [InlineData("--valid-bytes", "-5")]
   [InlineData("--train-source", "no-such-file.txt")]
   [InlineData("--bogus", "1")]
   public void MakeSlicesBadArgumentsReturnNonZero(string name, string value)
   {
      var (code, _, error) = ScaffoldTests.Run("make-slices", name, value, "--out-dir", Path.Combine(_dir, "bad"));
      Assert.NotEqual(0, code);
      Assert.False(string.IsNullOrWhiteSpace(error));
   }
}
