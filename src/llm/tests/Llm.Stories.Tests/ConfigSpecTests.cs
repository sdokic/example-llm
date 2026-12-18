using Llm.Stories.Core.Model;

namespace Llm.Stories.Tests;

public class ConfigSpecTests
{
   private static readonly StoriesConfig Base = new(Blocks: 3, DModel: 16, Heads: 4, FeedForward: 40, Context: 10, Vocab: 50);

   /// <summary>The parameter count worked out from the architecture, independent of the spec code.</summary>
   private static long Expected(StoriesConfig c)
   {
      long d = c.DModel;
      long perBlock = (2 * d)              // ln1 gain and bias
         + (4 * d * d)                     // wq, wk, wv, wo
         + (2 * d)                         // ln2 gain and bias
         + (d * c.FeedForward) + c.FeedForward   // w1, b1
         + ((long)c.FeedForward * d) + d;        // w2, b2
      return ((long)c.Vocab * d) + ((long)c.Context * d) + (c.Blocks * perBlock) + (2 * d);
   }

   [Theory]
   [InlineData(0, 16, 4, 40, 10, 50, "Blocks")]
   [InlineData(3, 0, 4, 40, 10, 50, "DModel")]
   [InlineData(3, 16, 0, 40, 10, 50, "Heads")]
   [InlineData(3, 16, 4, 0, 10, 50, "FeedForward")]
   [InlineData(3, 16, 4, 40, 0, 50, "Context")]
   [InlineData(3, 16, 4, 40, 10, 0, "Vocab")]
   [InlineData(3, -16, 4, 40, 10, 50, "DModel")]
   [InlineData(3, 18, 4, 40, 10, 50, "divisible")]
   public void InvalidConfigsAreRejectedWithTheFieldNamed(int blocks, int d, int heads, int ff, int context, int vocab, string mentioned)
   {
      var config = new StoriesConfig(blocks, d, heads, ff, context, vocab);

      Assert.Contains(config.Problems(), p => p.Contains(mentioned, StringComparison.Ordinal));
      var error = Assert.Throws<ArgumentException>(config.Validate);
      Assert.Contains(mentioned, error.Message);
      Assert.Throws<ArgumentException>(() => new StoriesSpec(config));
      Assert.Throws<ArgumentException>(() => new StoriesWeights(config));
   }

   [Fact]
   public void EveryProblemIsReportedNotOnlyTheFirst()
   {
      var problems = new StoriesConfig(0, 0, 0, 0, 0, 0).Problems();
      Assert.Equal(6, problems.Count);
   }

   [Fact]
   public void ValidConfigsHaveNoProblems()
   {
      Assert.Empty(Base.Problems());
      Assert.Empty(StoriesConfig.Default.Problems());
      Assert.Equal(16, StoriesConfig.Default.HeadSize);
   }

   [Fact]
   public void CountsAndTotalAreComputedFromTheConfig()
   {
      foreach (var config in new[] { Base, StoriesConfig.Default, StoriesTestSupport.TinyConfig, Base with { Blocks = 1 } })
      {
         var spec = new StoriesSpec(config);
         Assert.Equal(Expected(config), spec.Total);
         Assert.Equal(spec.Total, spec.Tensors.Sum(t => t.Count));
      }
   }

   [Fact]
   public void ChangingTheConfigChangesTheTotalAsExpected()
   {
      var baseTotal = new StoriesSpec(Base).Total;

      // One more block adds exactly one block's tensors.
      var more = new StoriesSpec(Base with { Blocks = 4 }).Total;
      Assert.Equal(Expected(Base with { Blocks = 4 }) - Expected(Base), more - baseTotal);
      Assert.True(more > baseTotal);

      Assert.Equal(baseTotal + (10L * Base.DModel), new StoriesSpec(Base with { Vocab = 60 }).Total);          // vocabulary rows
      Assert.Equal(baseTotal + (5L * Base.DModel), new StoriesSpec(Base with { Context = 15 }).Total);        // position rows
      Assert.NotEqual(baseTotal, new StoriesSpec(Base with { FeedForward = 48 }).Total);
      Assert.NotEqual(baseTotal, new StoriesSpec(Base with { DModel = 32 }).Total);
      Assert.Equal(baseTotal, new StoriesSpec(Base with { Heads = 2 }).Total);                                  // heads only split d_model
   }

   [Fact]
   public void TensorNamesIncludeTheBlockNumberAndAreStable()
   {
      var names = new StoriesSpec(Base).Tensors.Select(t => t.Name).ToArray();

      Assert.Equal(names.Length, names.Distinct().Count());
      Assert.Equal("tok_emb", names[0]);
      Assert.Equal("pos_emb", names[1]);
      Assert.Equal("ln_f.gain", names[^2]);
      Assert.Equal("ln_f.bias", names[^1]);

      string[] blockParts = ["ln1.gain", "ln1.bias", "attn.wq", "attn.wk", "attn.wv", "attn.wo", "ln2.gain", "ln2.bias", "ffn.w1", "ffn.b1", "ffn.w2", "ffn.b2"];
      for (var b = 0; b < Base.Blocks; b++)
         Assert.Equal(blockParts.Select(p => $"block{b}.{p}"), names.Skip(2 + (b * 12)).Take(12));
   }

   [Fact]
   public void OffsetsAreContiguousInFileOrderAndShapesFollowTheConfig()
   {
      var spec = new StoriesSpec(Base);
      var offset = 0;
      foreach (var tensor in spec.Tensors)
      {
         Assert.Equal(offset, tensor.Offset);
         offset += tensor.Count;
      }

      Assert.Equal(spec.Total, offset);
      Assert.Equal([50, 16], spec.Find("tok_emb").Shape);
      Assert.Equal([10, 16], spec.Find("pos_emb").Shape);
      Assert.Equal([16, 16], spec.Find("block2.attn.wo").Shape);
      Assert.Equal([16, 40], spec.Find("block1.ffn.w1").Shape);
      Assert.Equal([40], spec.Find("block1.ffn.b1").Shape);
      Assert.Equal([40, 16], spec.Find("block1.ffn.w2").Shape);
      Assert.Throws<KeyNotFoundException>(() => spec.Find("block3.attn.wq"));
      Assert.False(spec.Contains("tok_emb_out"));
   }
}
