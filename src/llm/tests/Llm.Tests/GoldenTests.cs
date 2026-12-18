using System.Text.Json;
using Llm.Core.Model;
using Llm.Core.Tensors;
using Llm.Core.Tokenization;

namespace Llm.Tests;

/// <summary>
/// Compares the C# forward pass with reference values from tests/reference/export_golden.py (an independent float64
/// implementation). The weights come from the fixture, so these tests do not depend on the C# random generator.
/// </summary>
public class GoldenTests
{
    private const float Tolerance = 1e-5f;

    private static readonly JsonDocument Golden = JsonDocument.Parse(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Golden", "forward-golden.json")));

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var c in Golden.RootElement.GetProperty("cases").EnumerateArray())
        {
            data.Add(c.GetProperty("name").GetString()!);
        }

        return data;
    }

    private static ModelConfig LoadConfig()
    {
        var c = Golden.RootElement.GetProperty("config");
        return new ModelConfig(
            c.GetProperty("vocabSize").GetInt32(),
            c.GetProperty("dModel").GetInt32(),
            c.GetProperty("contextLength").GetInt32(),
            c.GetProperty("heads").GetInt32(),
            c.GetProperty("feedForward").GetInt32());
    }

    private static Tensor ToTensor(JsonElement e) =>
        new(e.GetProperty("shape").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
            e.GetProperty("data").EnumerateArray().Select(x => (float)x.GetDouble()).ToArray());

    [Fact]
    public void FixtureConfigIsTheDefaultConfig() => Assert.Equal(ModelConfig.Default, LoadConfig());

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void ForwardPassMatchesReference(string caseName)
    {
        var config = LoadConfig();
        var weights = ModelWeights.FromJson(config, Golden.RootElement.GetProperty("weights").GetRawText());
        var model = new Transformer(weights);

        var testCase = Golden.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == caseName);
        var text = testCase.GetProperty("text").GetString()!;
        var tokens = testCase.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        Assert.Equal(tokens, new CharTokenizer().Encode(text));

        var trace = new ForwardTrace();
        model.Forward(tokens, trace);

        // Report the first tensor, in computation order, that differs, so the failing stage is obvious.
        var expected = testCase.GetProperty("tensors");
        Assert.Equal(expected.EnumerateObject().Count(), trace.Entries.Count);
        foreach (var (name, actual) in trace.Entries)
        {
            var reference = ToTensor(expected.GetProperty(name));
            Assert.True(reference.SameShape(actual), $"[{caseName}] {name}: shape [{string.Join(",", actual.Shape)}] vs reference [{string.Join(",", reference.Shape)}]");
            for (var i = 0; i < actual.Length; i++)
            {
                var diff = MathF.Abs(actual.Data[i] - reference.Data[i]);
                Assert.True(diff <= Tolerance, $"[{caseName}] first mismatch in '{name}' at flat index {i}: C# {actual.Data[i]:R} vs reference {reference.Data[i]:R} (diff {diff:E2})");
            }
        }
    }
}
