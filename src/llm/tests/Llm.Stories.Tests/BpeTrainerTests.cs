using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

public class BpeTrainerTests
{
   [Fact]
   public void FirstMergesFollowTheCountsByHand()
   {
      // Pieces: "ab" x1 and " ab" x2. Pair (a,b) occurs 3 times, then (space, 257) twice.
      var tokenizer = BpeTrainer.Train(["ab ab ab"], vocabSize: 4096);

      Assert.Equal([(97, 98), (32, 257)], tokenizer.Merges);
      Assert.Equal(259, tokenizer.VocabSize);
      Assert.Equal([257, 258, 258], tokenizer.Encode("ab ab ab"));
   }

   [Fact]
   public void TiesGoToTheSmallestPair()
   {
      // Pieces: "xy" x1, " zw" x2, " xy" x1. Three pairs occur twice: (32,z) (x,y) (z,w).
      // (32,122) is the smallest, so it is merged first; then (x,y) beats (257,w).
      var tokenizer = BpeTrainer.Train(["xy zw xy zw"], vocabSize: 4096);

      Assert.Equal([(32, 122), (120, 121), (257, 119)], tokenizer.Merges);
   }

   [Fact]
   public void VocabularyIsCappedAtTheRequestedSize()
   {
      var tokenizer = BpeTrainer.Train(["ab ab ab ab ab cd cd cd"], vocabSize: 258);
      Assert.Equal(258, tokenizer.VocabSize);
      Assert.Single(tokenizer.Merges);
   }

   [Fact]
   public void StopsWhenNoPairOccursTwice()
   {
      var tokenizer = BpeTrainer.Train(["abc"], vocabSize: 4096);
      Assert.Empty(tokenizer.Merges);
      Assert.Equal(257, tokenizer.VocabSize);
   }

   [Fact]
   public void SameInputGivesAnIdenticalTokenizerAndIdentity()
   {
      string[] stories = [.. Enumerable.Range(0, 200).Select(i => $"Once upon a time, number {i} had a little dog named Spot. The dog ran home.\n")];

      var a = BpeTrainer.Train(stories, 400);
      var b = BpeTrainer.Train(stories, 400);

      Assert.Equal(a.Merges, b.Merges);
      Assert.Equal(a.Identity, b.Identity);
      Assert.Equal(TokenizerFile.ToJson(a), TokenizerFile.ToJson(b));
   }

   [Fact]
   public void DifferentInputGivesADifferentIdentity()
   {
      var a = BpeTrainer.Train(["the cat sat on the mat. the cat ran."], 300);
      var b = BpeTrainer.Train(["a dog dug a deep hole. a dog dug."], 300);
      Assert.NotEqual(a.Identity, b.Identity);
   }

   [Fact]
   public void OrderOfStoriesDoesNotChangeTheResult()
   {
      string[] stories = ["the cat sat. the cat ran.", "a dog dug a hole. a dog ran.", "the end of the day."];
      var forward = BpeTrainer.Train(stories, 300);
      var backward = BpeTrainer.Train(stories.Reverse(), 300);
      Assert.Equal(forward.Identity, backward.Identity);
   }

   [Fact]
   public void OnlyTheGivenTextIsLearned()
   {
      var tokenizer = BpeTrainer.Train(["the cat sat on the mat. the cat sat."], 300);

      // "zebra" never appeared, so none of its byte pairs has a merge and it stays raw bytes.
      Assert.Equal("zebra"u8.ToArray().Select(b => (int)b), tokenizer.Encode("zebra"));
      // A word that did appear is merged into fewer tokens than its length.
      Assert.True(tokenizer.Encode(" the").Length < 4);
   }

   [Fact]
   public void MergesNeverCrossAPieceBoundary()
   {
      var tokenizer = BpeTrainer.Train([string.Concat(Enumerable.Repeat("cat. dog. cat. dog. ", 50))], 400);

      // Every merged token must decode to bytes that lie inside one piece of some text.
      for (var id = BpeTokenizer.FirstMergeId; id < tokenizer.VocabSize; id++)
      {
         var text = tokenizer.Decode([id]);
         var pieces = PieceSplitter.Split(text);
         Assert.True(pieces.Count == 1, $"Token {id} ({tokenizer.TokenText(id)}) spans {pieces.Count} pieces.");
      }
   }

   [Fact]
   public void BadVocabularySizeIsRejected()
   {
      Assert.Throws<ArgumentOutOfRangeException>(() => BpeTrainer.Train(["x"], 256));
   }

   [Fact]
   public void TheEndMarkerInTheTextIsNotLearned()
   {
      var tokenizer = BpeTrainer.Train(["a<|endoftext|>a<|endoftext|>a<|endoftext|>"], 300);
      Assert.Empty(tokenizer.Merges);
   }
}
