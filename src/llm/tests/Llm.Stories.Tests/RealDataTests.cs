using System.Security.Cryptography;
using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;

namespace Llm.Stories.Tests;

/// <summary>A <see cref="FactAttribute"/> that skips, with a stated reason, when the TinyStories
/// slices are not in <c>data/tinystories/</c> (they are large and not in git).</summary>
public sealed class RealDataFactAttribute : FactAttribute
{
   public RealDataFactAttribute()
   {
      if (RealData.Find() is null)
         Skip = "data/tinystories/train-20mb.txt and valid-2mb.txt not found; make them with the make-slices command (see data/stories/README.md).";
   }
}

internal static class RealData
{
   public static string? Find()
   {
      for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
      {
         var slices = Path.Combine(dir.FullName, "data", "tinystories");
         if (File.Exists(Path.Combine(slices, "train-20mb.txt")) && File.Exists(Path.Combine(slices, "valid-2mb.txt")))
            return dir.FullName;
      }

      return null;
   }

   public static string Train => Path.Combine(Find()!, "data", "tinystories", "train-20mb.txt");

   public static string Valid => Path.Combine(Find()!, "data", "tinystories", "valid-2mb.txt");
}

/// <summary>Checks on the real slices. They take several seconds, so they carry a trait that
/// <c>dotnet test --filter "Category!=RealData"</c> leaves out.</summary>
[Trait("Category", "RealData")]
public class RealDataTests
{
   [RealDataFact]
   public void SlicesMatchTheRecordedHashes()
   {
      Assert.Equal(SliceMaker.RecordedTrainSha256, Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(RealData.Train))));
      Assert.Equal(SliceMaker.RecordedValidSha256, Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(RealData.Valid))));
   }

   [RealDataFact]
   public void NoValidationStoryIsInTheTrainingSlice()
   {
      var validHashes = StoryReader.Read(RealData.Valid).Select(b => Convert.ToHexStringLower(SHA256.HashData(b.Body))).ToHashSet();
      var leaked = StoryReader.Read(RealData.Train).Count(b => validHashes.Contains(Convert.ToHexStringLower(SHA256.HashData(b.Body))));
      Assert.Equal(0, leaked);
   }

   [RealDataFact]
   public void TokenizerTrainedOnTheFirstMegabyteRoundTripsEveryStoryOfBothSlices()
   {
      // A small training sample keeps this fast; the round trip does not depend on how good the merges are.
      var sample = new List<string>();
      var bytes = 0;
      foreach (var story in StoryReader.ReadTexts(RealData.Train))
      {
         sample.Add(story);
         bytes += story.Length;
         if (bytes >= 1_000_000)
            break;
      }

      var tokenizer = BpeTrainer.Train(sample, 1024);

      foreach (var path in new[] { RealData.Train, RealData.Valid })
      {
         var count = 0;
         foreach (var story in StoryReader.ReadTexts(path))
         {
            var ids = tokenizer.Encode(story);
            Assert.True(story == tokenizer.Decode(ids), $"{Path.GetFileName(path)} story {count}: round trip changed the text.");
            count++;
         }

         Assert.True(count > 1000);
      }
   }

   [RealDataFact]
   public void TheCommittedTokenizerRoundTripsEveryStoryAndTokenFilesMatch()
   {
      var tokenizerPath = Path.Combine(RealData.Find()!, "data", "stories", "tokenizer.json");
      if (!File.Exists(tokenizerPath))
         return; // not made yet on this machine

      var tokenizer = TokenizerFile.Load(tokenizerPath);
      foreach (var path in new[] { RealData.Train, RealData.Valid })
         foreach (var story in StoryReader.ReadTexts(path))
            Assert.Equal(story, tokenizer.Decode(tokenizer.Encode(story)));

      var validTokens = Path.Combine(RealData.Find()!, "data", "stories", "valid.tokens.bin");
      if (File.Exists(validTokens))
      {
         var reader = TokenFileReader.Open(validTokens, tokenizer);
         Assert.Equal(StoryReader.Read(RealData.Valid).Count(), reader.StoryCount);
      }
   }
}
