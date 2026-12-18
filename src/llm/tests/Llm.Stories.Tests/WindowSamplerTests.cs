using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;

namespace Llm.Stories.Tests;

public class WindowSamplerTests : IDisposable
{
   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-windows-" + Guid.NewGuid().ToString("N"));

   public WindowSamplerTests() => Directory.CreateDirectory(_dir);

   public void Dispose() => Directory.Delete(_dir, recursive: true);

   /// <summary>A token file whose id at position <c>i</c> is <c>i mod 250</c> (plus end tokens): a window
   /// can be checked by arithmetic.</summary>
   private TokenFileReader CountingTokens(out long length)
   {
      var tokenizer = new BpeTokenizer([]);
      // 'A'..'z' bytes are fine; build one story per 100 characters.
      var stories = Enumerable.Range(0, 20).Select(s => new string(Enumerable.Range(0, 100).Select(i => (char)('a' + ((s * 100) + i) % 26)).ToArray()));
      var path = Path.Combine(_dir, "t.tokens.bin");
      TokenFiles.Write(path, tokenizer, stories);
      var reader = TokenFileReader.Open(path, tokenizer);
      length = reader.Length;
      return reader;
   }

   [Fact]
   public void TheSameSeedStepAndIndexGiveTheSameStart()
   {
      Assert.Equal(WindowSampler.Start(42, 7, 3, 10_000, 128), WindowSampler.Start(42, 7, 3, 10_000, 128));
   }

   [Fact]
   public void StartsAreAFunctionOfSeedStepAndIndexNotOfCallOrder()
   {
      var first = WindowSampler.Start(42, 500, 2, 1_000_000, 128);
      for (var s = 0; s < 100; s++)
         _ = WindowSampler.Start(42, s, 0, 1_000_000, 128);
      Assert.Equal(first, WindowSampler.Start(42, 500, 2, 1_000_000, 128));
   }

   [Fact]
   public void DifferentStepsIndicesAndSeedsDiffer()
   {
      var steps = Enumerable.Range(0, 200).Select(s => WindowSampler.Start(42, s, 0, 1_000_000, 128)).Distinct().Count();
      var indices = Enumerable.Range(0, 200).Select(i => WindowSampler.Start(42, 0, i, 1_000_000, 128)).Distinct().Count();
      var seeds = Enumerable.Range(0, 200).Select(s => WindowSampler.Start(s, 0, 0, 1_000_000, 128)).Distinct().Count();

      Assert.True(steps > 190, $"{steps} distinct starts over 200 steps");
      Assert.True(indices > 190);
      Assert.True(seeds > 190);
   }

   [Fact]
   public void EveryStartIsInsideTheArrayAndTheWholeRangeIsReached()
   {
      const int tokens = 1000, context = 128;
      var starts = Enumerable.Range(0, 5000).Select(s => WindowSampler.Start(1, s, s % 16, tokens, context)).ToArray();

      Assert.All(starts, s => Assert.InRange(s, 0, tokens - context - 1));
      Assert.True(starts.Min() < 20);
      Assert.True(starts.Max() > tokens - context - 20);
   }

   [Fact]
   public void ExactlyOneWindowFitsWhenTheArrayIsAsLongAsAWindow()
   {
      Assert.Equal(0, WindowSampler.Start(5, 3, 1, 129, 128));
      Assert.Throws<ArgumentException>(() => WindowSampler.Start(5, 3, 1, 128, 128));
   }

   [Fact]
   public void InputsAndTargetsAreShiftedByOne()
   {
      var tokens = CountingTokens(out _);
      const int batch = 3, context = 10;
      var inputs = new int[batch * context];
      var targets = new int[batch * context];

      WindowSampler.FillBatch(tokens, 9, 4, batch, context, inputs, targets);

      for (var i = 0; i < batch; i++)
      {
         var start = WindowSampler.Start(9, 4, i, tokens.Length, context);
         var window = tokens.Window(start, context + 1).ToArray();
         for (var p = 0; p < context; p++)
         {
            Assert.Equal(window[p], inputs[(i * context) + p]);
            Assert.Equal(window[p + 1], targets[(i * context) + p]);
         }

         // Inside a window every target is the next input.
         for (var p = 0; p + 1 < context; p++)
            Assert.Equal(targets[(i * context) + p], inputs[(i * context) + p + 1]);
      }
   }

   [Fact]
   public void ValidationWindowsAreEvenlySpacedAndNeverChange()
   {
      var starts = WindowSampler.ValidationStarts(100_000, 128, 64);

      Assert.Equal(64, starts.Length);
      Assert.Equal(0, starts[0]);
      Assert.Equal(100_000 - 128 - 1, starts[^1]);
      Assert.Equal(starts, WindowSampler.ValidationStarts(100_000, 128, 64));

      var gaps = starts.Zip(starts.Skip(1), (a, b) => b - a).ToArray();
      Assert.All(gaps, g => Assert.True(g > 0));
      Assert.True(gaps.Max() - gaps.Min() <= 1, "spacing differs by at most 1");
   }

   [Fact]
   public void ValidationHandlesFewStartsAndOneWindow()
   {
      Assert.Equal([0L], WindowSampler.ValidationStarts(1000, 128, 1));
      Assert.Equal([0L, 1L, 2L], WindowSampler.ValidationStarts(131, 128, 64));   // only 3 valid starts: each used once
      Assert.Throws<ArgumentException>(() => WindowSampler.ValidationStarts(100, 128, 8));
      Assert.Throws<ArgumentOutOfRangeException>(() => WindowSampler.ValidationStarts(1000, 128, 0));
   }
}
