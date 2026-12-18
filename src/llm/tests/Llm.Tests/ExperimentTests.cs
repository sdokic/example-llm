using Llm.Core.Model;
using Llm.Core.Tensors;

namespace Llm.Tests;

public class ExperimentTests
{
    private static readonly ModelWeights Weights = ModelWeights.CreateRandom(ModelConfig.Default, 42);
    private static readonly Transformer Model = new(Weights);
    private static readonly int[] Tokens = [7, 4, 11, 11, 14, 26, 22];

    private static ForwardTrace Trace(Transformer m, ForwardOptions? options = null)
    {
        var trace = new ForwardTrace();
        m.Forward(Tokens, trace, options);
        return trace;
    }

    private static ForwardOptions Ablate(params int[] heads) => new() { AblatedHeads = new HashSet<int>(heads) };

    // Criterion 1
    [Fact]
    public void NoAblatedHeadsGivesTheBaselineExactly()
    {
        var baseline = Model.Forward(Tokens);
        Assert.Equal(baseline.Probabilities.Data, Model.Forward(Tokens, null, ForwardOptions.Default).Probabilities.Data);
        Assert.Equal(baseline.Probabilities.Data, Model.Forward(Tokens, null, Ablate()).Probabilities.Data);
    }

    [Fact]
    public void AblatedHeadOutputIsZeroAndTheOtherHeadIsUnchanged()
    {
        var baseline = Trace(Model);
        var ablated = Trace(Model, Ablate(0));

        Assert.All(ablated["block0.attn.head0.output"].Data, v => Assert.Equal(0f, v));
        Assert.Contains(baseline["block0.attn.head0.output"].Data, v => v != 0f);
        Assert.Equal(baseline["block0.attn.head1.output"].Data, ablated["block0.attn.head1.output"].Data);
        // The ablated head still computes its attention; only its output is zeroed.
        Assert.Equal(baseline["block0.attn.head0.weights"].Data, ablated["block0.attn.head0.weights"].Data);
    }

    [Fact]
    public void AblationKeepsTraceNamesAndShapes()
    {
        var baseline = Trace(Model);
        var ablated = Trace(Model, Ablate(1));
        Assert.Equal(baseline.Entries.Select(e => e.Key), ablated.Entries.Select(e => e.Key));
        Assert.Equal(baseline.Entries.Select(e => e.Value.Shape), ablated.Entries.Select(e => e.Value.Shape));
    }

    [Fact]
    public void AblationChangesTheResult()
    {
        var baseline = Model.Forward(Tokens).Probabilities.Data;
        Assert.NotEqual(baseline, Model.Forward(Tokens, null, Ablate(0)).Probabilities.Data);
        Assert.NotEqual(baseline, Model.Forward(Tokens, null, Ablate(1)).Probabilities.Data);
    }

    [Fact]
    public void AblatingEveryHeadStillRunsAndProbabilitiesSumToOne()
    {
        var r = Model.Forward(Tokens, null, Ablate(0, 1));
        for (var i = 0; i < Tokens.Length; i++)
        {
            Assert.Equal(1f, r.Probabilities.Row(i).ToArray().Sum(), 1e-5f);
        }
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void AblatingAHeadThatDoesNotExistThrows(int head)
    {
        var e = Assert.Throws<ArgumentOutOfRangeException>(() => Model.Forward(Tokens, null, Ablate(head)));
        Assert.Contains("does not exist", e.Message);
    }

    // Criterion 2
    [Fact]
    public void WithValueChangesExactlyOneValueAndLeavesTheOriginalAlone()
    {
        var name = ParamNames.Wq;
        var before = Weights.Get(name).Data.ToArray();
        var copy = Weights.WithValue(name, 10, 3.5f);

        var diffs = Enumerable.Range(0, before.Length).Where(i => copy.Get(name).Data[i] != before[i]).ToArray();
        Assert.Equal([10], diffs);
        Assert.Equal(3.5f, copy.Get(name).Data[10]);
        Assert.Equal(before, Weights.Get(name).Data); // original untouched
    }

    [Fact]
    public void WithValueSharesTensorsItDidNotEdit()
    {
        var copy = Weights.WithValue(ParamNames.Wq, 0, 1f);
        Assert.Same(Weights.Get(ParamNames.Wk), copy.Get(ParamNames.Wk));
        Assert.NotSame(Weights.Get(ParamNames.Wq), copy.Get(ParamNames.Wq));
    }

    [Fact]
    public void AnEditedCopyChangesTheOutputAndTheOriginalModelDoesNot()
    {
        var baseline = Model.Forward(Tokens).Probabilities.Data;
        var edited = new Transformer(Weights.WithValue(ParamNames.W1, 3, 5f));
        Assert.NotEqual(baseline, edited.Forward(Tokens).Probabilities.Data);
        Assert.Equal(baseline, Model.Forward(Tokens).Probabilities.Data);
    }

    [Fact]
    public void TheForwardPassDoesNotWriteToWeights()
    {
        var snapshot = Weights.Spec.Parameters.ToDictionary(p => p.Name, p => Weights.Get(p.Name).Data.ToArray());
        Model.Forward(Tokens, new ForwardTrace(), Ablate(0));
        foreach (var p in Weights.Spec.Parameters)
        {
            Assert.Equal(snapshot[p.Name], Weights.Get(p.Name).Data);
        }
    }

    [Fact]
    public void WithValueRejectsAnUnknownTensor()
    {
        Assert.Throws<KeyNotFoundException>(() => Weights.WithValue("nope", 0, 1f));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(64)] // block0.attn.wq is 8 x 8 = 64 values
    public void WithValueRejectsAnIndexOutsideTheTensor(int index)
    {
        var e = Assert.Throws<ArgumentOutOfRangeException>(() => Weights.WithValue(ParamNames.Wq, index, 1f));
        Assert.Contains(ParamNames.Wq, e.Message);
        Assert.Contains("0 to 63", e.Message);
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void WithValueRejectsAValueThatIsNotFinite(float value)
    {
        var e = Assert.Throws<ArgumentException>(() => Weights.WithValue(ParamNames.Wq, 0, value));
        Assert.Contains("finite", e.Message);
    }
}
