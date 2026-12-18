using Llm.Core.Model;
using Llm.Core.Tensors;

namespace Llm.Tests;

public class ModelSpecTests
{
    [Fact]
    public void DefaultConfigMatchesTheSpec()
    {
        var c = ModelConfig.Default;
        Assert.Equal((28, 8, 16, 2, 20, 4), (c.VocabSize, c.DModel, c.ContextLength, c.Heads, c.FeedForward, c.HeadSize));
    }

    [Fact]
    public void DModelMustBeDivisibleByHeads() =>
        Assert.Throws<ArgumentException>(() => new ModelConfig(28, 8, 16, 3, 20));

    [Fact]
    public void SizesMustBePositive() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new ModelConfig(0, 8, 16, 2, 20));

    [Theory]
    [InlineData(16, 936)]
    [InlineData(18, 970)]
    [InlineData(20, 1004)]
    public void TotalCountMatchesHandComputation(int feedForward, int expected)
    {
        var spec = ParameterSpec.For(new ModelConfig(28, 8, 16, 2, feedForward));
        Assert.Equal(expected, spec.TotalCount);
    }

    [Fact]
    public void PerTensorCountsForDefaultConfig()
    {
        var spec = ParameterSpec.For(ModelConfig.Default);
        var counts = spec.Parameters.ToDictionary(p => p.Name, p => p.Count);
        Assert.Equal(224, counts[ParamNames.TokEmb]);
        Assert.Equal(128, counts[ParamNames.PosEmb]);
        Assert.Equal(64, counts[ParamNames.Wq]);
        Assert.Equal(160, counts[ParamNames.W1]);
        Assert.Equal(20, counts[ParamNames.B1]);
        Assert.Equal(160, counts[ParamNames.W2]);
        Assert.Equal(8, counts[ParamNames.B2]);
        Assert.Equal(8, counts[ParamNames.LnFGain]);
        Assert.Equal(1004, counts.Values.Sum());
    }

    [Fact]
    public void ParameterNamesAreUnique()
    {
        var names = ParameterSpec.For(ModelConfig.Default).Parameters.Select(p => p.Name).ToList();
        Assert.Equal(names.Count, names.Distinct().Count());
    }

    [Fact]
    public void RandomWeightsMatchTheSpecAndAreSeeded()
    {
        var a = ModelWeights.CreateRandom(ModelConfig.Default, 1);
        var b = ModelWeights.CreateRandom(ModelConfig.Default, 1);
        var c = ModelWeights.CreateRandom(ModelConfig.Default, 2);
        Assert.Equal(a.Get(ParamNames.Wq).Data, b.Get(ParamNames.Wq).Data);
        Assert.NotEqual(a.Get(ParamNames.Wq).Data, c.Get(ParamNames.Wq).Data);
        Assert.All(a.Get(ParamNames.Ln1Gain).Data, v => Assert.Equal(1f, v));
        Assert.All(a.Get(ParamNames.B1).Data, v => Assert.Equal(0f, v));
        Assert.All(a.Get(ParamNames.LnFBias).Data, v => Assert.Equal(0f, v));
    }

    [Fact]
    public void WeightsJsonRoundTrips()
    {
        var a = ModelWeights.CreateRandom(ModelConfig.Default, 3);
        var b = ModelWeights.FromJson(ModelConfig.Default, a.ToJson());
        foreach (var p in a.Spec.Parameters)
        {
            Assert.Equal(a.Get(p.Name).Data, b.Get(p.Name).Data);
            Assert.Equal(p.Shape, b.Get(p.Name).Shape);
        }
    }

    [Fact]
    public void MissingTensorIsReportedByName()
    {
        var tensors = Tensors(ModelWeights.CreateRandom(ModelConfig.Default, 1));
        tensors.Remove(ParamNames.Wo);
        var e = Assert.Throws<InvalidDataException>(() => new ModelWeights(ModelConfig.Default, tensors));
        Assert.Contains(ParamNames.Wo, e.Message);
    }

    [Fact]
    public void WrongShapeIsReportedByName()
    {
        var tensors = Tensors(ModelWeights.CreateRandom(ModelConfig.Default, 1));
        tensors[ParamNames.Wq] = new Tensor([4, 16]);
        var e = Assert.Throws<InvalidDataException>(() => new ModelWeights(ModelConfig.Default, tensors));
        Assert.Contains(ParamNames.Wq, e.Message);
        Assert.Contains("[4, 16]", e.Message);
    }

    [Fact]
    public void UnknownTensorIsRejected()
    {
        var tensors = Tensors(ModelWeights.CreateRandom(ModelConfig.Default, 1));
        tensors["block9.mystery"] = new Tensor([1]);
        var e = Assert.Throws<InvalidDataException>(() => new ModelWeights(ModelConfig.Default, tensors));
        Assert.Contains("block9.mystery", e.Message);
    }

    [Fact]
    public void JsonWithInconsistentShapeAndDataIsRejected()
    {
        var e = Assert.Throws<InvalidDataException>(() =>
            ModelWeights.FromJson(ModelConfig.Default, """{ "tok_emb": { "shape": [2, 2], "data": [1, 2, 3] } }"""));
        Assert.Contains("tok_emb", e.Message);
    }

    private static Dictionary<string, Tensor> Tensors(ModelWeights w) =>
        w.Spec.Parameters.ToDictionary(p => p.Name, p => w.Get(p.Name));
}
