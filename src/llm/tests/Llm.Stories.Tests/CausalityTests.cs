using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Tests;

public class CausalityTests
{
   private static readonly StoriesConfig Config = StoriesTestSupport.TinyConfig with { Blocks = 3 };

   [Theory]
   [InlineData(0)]
   [InlineData(1)]
   [InlineData(3)]
   [InlineData(5)]
   public void ChangingATokenLeavesEarlierPositionsBitIdentical(int changed)
   {
      var weights = StoriesTestSupport.RandomWeights(Config, 3);
      const int batch = 2, positions = 6;
      var tokens = StoriesTestSupport.RandomTokens(batch * positions, Config.Vocab, 4);
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);

      var before = model.Forward(weights, tokens, batch, positions, new StoriesActivations(Config, batch, positions)).ToArray();

      // Change token `changed` in the first window only.
      var altered = (int[])tokens.Clone();
      altered[changed] = (altered[changed] + 7) % Config.Vocab;
      var after = model.Forward(weights, altered, batch, positions, new StoriesActivations(Config, batch, positions)).ToArray();

      var v = Config.Vocab;
      for (var i = 0; i < changed; i++)
         Assert.True(before.AsSpan(i * v, v).SequenceEqual(after.AsSpan(i * v, v)), $"position {i} changed when token {changed} changed");

      // The change is visible from its own position on.
      Assert.False(before.AsSpan(changed * v, v).SequenceEqual(after.AsSpan(changed * v, v)));
      // The other window is untouched.
      Assert.True(before.AsSpan(positions * v, positions * v).SequenceEqual(after.AsSpan(positions * v, positions * v)));
   }

   [Fact]
   public void AttentionAboveTheDiagonalIsExactlyZeroAndRowsSumToOne()
   {
      var weights = StoriesTestSupport.RandomWeights(Config, 6);
      const int batch = 2, positions = 6;
      var act = new StoriesActivations(Config, batch, positions);
      new StoriesTransformer(new ManagedMatMul(1), 1).Forward(weights, StoriesTestSupport.RandomTokens(batch * positions, Config.Vocab, 7), batch, positions, act);

      foreach (var block in act.Blocks)
      {
         for (var wh = 0; wh < batch * Config.Heads; wh++)
         {
            for (var i = 0; i < positions; i++)
            {
               var row = block.Attention.AsSpan(((wh * positions) + i) * positions, positions);
               for (var j = i + 1; j < positions; j++)
                  Assert.Equal(0f, row[j]);

               Assert.Equal(1.0, row.ToArray().Sum(x => (double)x), 5);
               Assert.All(row[..(i + 1)].ToArray(), x => Assert.True(x > 0f));
            }
         }
      }
   }

   [Fact]
   public void FirstPositionAttendsOnlyToItself()
   {
      var weights = StoriesTestSupport.RandomWeights(Config, 9);
      var act = new StoriesActivations(Config, 1, 4);
      new StoriesTransformer(new ManagedMatMul(1), 1).Forward(weights, [1, 2, 3, 4], 1, 4, act);
      Assert.Equal(1f, act.Blocks[0].Attention[0]);
   }

   [Fact]
   public void ShorterWindowsGiveTheSameEarlyPositionsAsLongerOnes()
   {
      // Positions are 0..T-1, so the first three positions of a window do not depend on how long it is.
      var weights = StoriesTestSupport.RandomWeights(Config, 13);
      int[] longTokens = [4, 8, 15, 16, 2, 3];
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);

      var longRun = model.Forward(weights, longTokens, 1, 6, new StoriesActivations(Config, 1, 6)).ToArray();
      var shortRun = model.Forward(weights, longTokens.AsSpan(0, 3), 1, 3, new StoriesActivations(Config, 1, 3)).ToArray();

      Assert.True(longRun.AsSpan(0, 3 * Config.Vocab).SequenceEqual(shortRun));
   }
}
