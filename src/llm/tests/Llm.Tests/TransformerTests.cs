using Llm.Core.Model;
using Llm.Core.Tensors;

namespace Llm.Tests;

public class TransformerTests
{
    private static readonly Transformer Model = new(ModelWeights.CreateRandom(ModelConfig.Default, 42));

    private static readonly int[] Tokens = [7, 4, 11, 11, 14, 26, 22]; // "hello w"

    [Fact]
    public void OutputShapesAreTokensByVocab()
    {
        var r = Model.Forward(Tokens);
        Assert.Equal([7, 28], r.Logits.Shape);
        Assert.Equal([7, 28], r.Probabilities.Shape);
    }

    [Fact]
    public void ProbabilitiesSumToOneAtEveryPosition()
    {
        var r = Model.Forward(Tokens);
        for (var i = 0; i < Tokens.Length; i++)
        {
            Assert.Equal(1f, r.Probabilities.Row(i).ToArray().Sum(), 1e-5f);
        }
    }

    [Fact]
    public void ForwardIsDeterministic()
    {
        Assert.Equal(Model.Forward(Tokens).Logits.Data, Model.Forward(Tokens).Logits.Data);
    }

    [Fact]
    public void EarlierPositionsDoNotDependOnLaterTokens()
    {
        var a = Model.Forward(Tokens);
        var changed = (int[])Tokens.Clone();
        changed[^1] = 3;
        var b = Model.Forward(changed);
        for (var i = 0; i < Tokens.Length - 1; i++)
        {
            Assert.Equal(a.Logits.Row(i).ToArray(), b.Logits.Row(i).ToArray());
        }

        Assert.NotEqual(a.Logits.Row(Tokens.Length - 1).ToArray(), b.Logits.Row(Tokens.Length - 1).ToArray());
    }

    [Fact]
    public void FullContextIsAllowedAndOneMoreThrows()
    {
        Assert.Equal(16, Model.Forward(new int[16]).Logits.Rows);
        Assert.Throws<ArgumentException>(() => Model.Forward(new int[17]));
    }

    [Fact]
    public void EmptyInputThrows() => Assert.Throws<ArgumentException>(() => Model.Forward([]));

    [Fact]
    public void TokenOutsideVocabularyThrows() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => Model.Forward([28]));

    [Fact]
    public void TraceGivesExactlyTheSameResultAsThePlainPass()
    {
        var plain = Model.Forward(Tokens);
        var trace = new ForwardTrace();
        var traced = Model.Forward(Tokens, trace);
        Assert.Equal(plain.Logits.Data, traced.Logits.Data);
        Assert.Equal(plain.Probabilities.Data, traced.Probabilities.Data);
        Assert.Same(traced.Logits, trace["logits"]);
        Assert.Equal(Tokens, trace.Tokens);
    }

    [Fact]
    public void TraceRecordsEveryStageWithTheRightShape()
    {
        var trace = new ForwardTrace();
        Model.Forward(Tokens, trace);
        const int t = 7;
        var expected = new Dictionary<string, int[]>
        {
            ["tok_embedding"] = [t, 8],
            ["pos_embedding"] = [t, 8],
            ["embedding_sum"] = [t, 8],
            ["block0.ln1"] = [t, 8],
            ["block0.attn.q"] = [t, 8],
            ["block0.attn.k"] = [t, 8],
            ["block0.attn.v"] = [t, 8],
            ["block0.attn.concat"] = [t, 8],
            ["block0.attn.out"] = [t, 8],
            ["block0.resid1"] = [t, 8],
            ["block0.ln2"] = [t, 8],
            ["block0.ffn.pre"] = [t, 20],
            ["block0.ffn.act"] = [t, 20],
            ["block0.ffn.out"] = [t, 8],
            ["block0.resid2"] = [t, 8],
            ["ln_f"] = [t, 8],
            ["logits"] = [t, 28],
            ["probabilities"] = [t, 28],
        };
        foreach (var head in new[] { 0, 1 })
        {
            foreach (var part in new[] { "q", "k", "v", "output" })
            {
                expected[$"block0.attn.head{head}.{part}"] = [t, 4];
            }

            foreach (var part in new[] { "scores", "masked_scores", "weights" })
            {
                expected[$"block0.attn.head{head}.{part}"] = [t, t];
            }
        }

        Assert.Equal(expected.Count, trace.Entries.Count);
        foreach (var (name, shape) in expected)
        {
            Assert.True(trace.Contains(name), $"missing {name}");
            Assert.Equal(shape, trace[name].Shape);
        }
    }

    [Fact]
    public void AttentionRowsSumToOneAndAreCausal()
    {
        var trace = new ForwardTrace();
        Model.Forward(Tokens, trace);
        foreach (var head in new[] { 0, 1 })
        {
            var w = trace[$"block0.attn.head{head}.weights"];
            for (var i = 0; i < w.Rows; i++)
            {
                Assert.Equal(1f, w.Row(i).ToArray().Sum(), 1e-5f);
                for (var j = i + 1; j < w.Cols; j++)
                {
                    Assert.Equal(0f, w[i, j]);
                }
            }
        }
    }

    [Fact]
    public void ResidualStreamIsInputPlusSubLayerOutput()
    {
        var trace = new ForwardTrace();
        Model.Forward(Tokens, trace);
        Assert.Equal(TensorOps.Add(trace["embedding_sum"], trace["block0.attn.out"]).Data, trace["block0.resid1"].Data);
        Assert.Equal(TensorOps.Add(trace["block0.resid1"], trace["block0.ffn.out"]).Data, trace["block0.resid2"].Data);
    }

    [Fact]
    public void OutputProjectionUsesTheTiedEmbedding()
    {
        // logits = ln_f . tok_emb^T, so the logit for token j is the dot product of ln_f with row j of tok_emb
        var w = ModelWeights.CreateRandom(ModelConfig.Default, 42);
        var trace = new ForwardTrace();
        new Transformer(w).Forward(Tokens, trace);
        var emb = w.Get(ParamNames.TokEmb);
        var lnF = trace["ln_f"];
        var expected = 0f;
        for (var c = 0; c < 8; c++)
        {
            expected += lnF[3, c] * emb[5, c];
        }

        Assert.Equal(expected, trace["logits"][3, 5], 1e-5f);
    }
}
