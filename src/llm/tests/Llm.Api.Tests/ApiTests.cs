using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;

namespace Llm.Api.Tests;

public sealed class ApiTests : IClassFixture<ApiFactory>
{
    private readonly ApiFactory _factory;
    private readonly HttpClient _client;

    public ApiTests(ApiFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    // Criterion 3
    [Fact]
    public async Task Model_ReturnsConfigVocabularyAndComputedCounts()
    {
        var model = await _client.GetFromJsonAsync<ModelResponse>("/api/model");

        Assert.NotNull(model);
        var spec = ParameterSpec.For(ModelConfig.Default);
        Assert.Equal(spec.TotalCount, model.TotalParameters);
        Assert.Equal(model.TotalParameters, model.Parameters.Sum(p => p.Count));
        Assert.Equal(spec.Parameters.Select(p => p.Name), model.Parameters.Select(p => p.Name));
        Assert.All(model.Parameters, p => Assert.Equal(p.Shape.Aggregate(1, (a, b) => a * b), p.Count));
        Assert.Equal(28, model.Config.VocabSize);
        Assert.Equal(model.Config.DModel / model.Config.Heads, model.Config.HeadSize);
        Assert.Equal(28, model.Vocabulary.Length);
        Assert.Contains("toy grammar", model.WeightsNote);
        Assert.DoesNotContain("untrained", model.WeightsNote);
    }

    // Criterion 4
    [Fact]
    public async Task Weights_MatchModelNamesShapesAndLoadedValues()
    {
        var model = await _client.GetFromJsonAsync<ModelResponse>("/api/model");
        var weights = await _client.GetFromJsonAsync<WeightsResponse>("/api/weights");

        Assert.NotNull(model);
        Assert.NotNull(weights);
        Assert.Equal(model.Parameters.Select(p => p.Name), weights.Tensors.Select(t => t.Name));
        foreach (var t in weights.Tensors)
        {
            var expected = _factory.Weights.Get(t.Name);
            Assert.Equal(expected.Shape, t.Shape);
            Assert.Equal(expected.Data, t.Values);
        }
    }

    // Criterion 5
    [Fact]
    public async Task Forward_ReturnsTheSameTraceAsLlmCore()
    {
        const string text = "the cat sat.";
        var response = await _client.PostAsJsonAsync("/api/forward", new ForwardRequest(text));
        response.EnsureSuccessStatusCode();
        var body = await response.Content.ReadFromJsonAsync<ForwardResponse>();

        Assert.NotNull(body);
        var tokenizer = new CharTokenizer();
        var tokens = tokenizer.Encode(text);
        Assert.Equal(tokens, body.Tokens);
        Assert.Equal(text.Select(c => c.ToString()), body.TokenTexts);

        var trace = new ForwardTrace();
        new Transformer(_factory.Weights).Forward(tokens, trace);
        Assert.Equal(trace.Entries.Select(e => e.Key), body.Trace.Select(t => t.Name));
        foreach (var (entry, dto) in trace.Entries.Zip(body.Trace))
        {
            Assert.Equal(entry.Value.Shape, dto.Shape);
            Assert.Equal(entry.Value.Data, dto.Values);
        }
    }

    [Fact]
    public async Task Forward_ProbabilityAndAttentionRowsSumToOne()
    {
        var body = await (await _client.PostAsJsonAsync("/api/forward", new ForwardRequest("hello"))).Content
            .ReadFromJsonAsync<ForwardResponse>();

        Assert.NotNull(body);
        foreach (var name in new[] { "probabilities", "block0.attn.head0.weights", "block0.attn.head1.weights" })
        {
            var t = body.Trace.Single(x => x.Name == name);
            var cols = t.Shape[1];
            for (var row = 0; row < t.Shape[0]; row++)
            {
                Assert.Equal(1f, t.Values.Skip(row * cols).Take(cols).Sum(), 1e-4f);
            }
        }
    }

    // Criterion 6
    [Fact]
    public async Task Generate_StreamsOneLinePerStepAndIsDeterministic()
    {
        var request = new GenerateRequest("the ", Temperature: 1f, TopK: 5, Seed: 123, Steps: 6);

        var first = await GenerateAsync(request);
        var second = await GenerateAsync(request);

        Assert.Equal(6, first.Count);
        Assert.Equal(Enumerable.Range(0, 6), first.Select(s => s.Step));
        Assert.All(first, s => Assert.Equal(28, s.Probabilities.Length));
        Assert.Equal(first.Select(s => s.Token), second.Select(s => s.Token));
        Assert.Equal(first.SelectMany(s => s.Probabilities), second.SelectMany(s => s.Probabilities));
    }

    [Fact]
    public async Task Generate_MatchesLlmCoreSampler()
    {
        var steps = await GenerateAsync(new GenerateRequest("ab", Temperature: 0.8f, TopK: 0, Seed: 9, Steps: 5));

        var expected = Sampler.Generate(new Transformer(_factory.Weights), new CharTokenizer(), "ab", 5, 0.8f, 0, 9).ToList();
        Assert.Equal(expected.Select(s => s.Token), steps.Select(s => s.Token));
    }

    [Fact]
    public async Task Generate_DifferentSeedsGiveDifferentStreams()
    {
        var a = await GenerateAsync(new GenerateRequest("the ", 1.5f, null, 1, 32));
        var b = await GenerateAsync(new GenerateRequest("the ", 1.5f, null, 2, 32));

        Assert.NotEqual(a.Select(s => s.Token), b.Select(s => s.Token));
    }

    [Fact]
    public async Task Generate_TemperatureZeroPicksTheMostLikelyToken()
    {
        var steps = await GenerateAsync(new GenerateRequest("the ", Temperature: 0f, TopK: null, Seed: 5, Steps: 4));

        Assert.All(steps, s =>
        {
            Assert.Equal(1f, s.Probabilities[s.Token]);
            Assert.Equal(1f, s.Probabilities.Sum());
        });
    }

    [Fact]
    public async Task Generate_UsesNdjsonContentType()
    {
        var response = await _client.PostAsJsonAsync("/api/generate", new GenerateRequest("a", null, null, null, 2));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("application/x-ndjson", response.Content.Headers.ContentType?.MediaType);
    }

    // Criterion 7
    [Theory]
    [InlineData("forward", """{"text":""}""", "text")]
    [InlineData("forward", """{}""", "text")]
    [InlineData("forward", """{"text":"Hello!"}""", "text")]
    [InlineData("forward", """{"text":"aaaaaaaaaaaaaaaaa"}""", "text")]
    [InlineData("generate", """{"prompt":""}""", "prompt")]
    [InlineData("generate", """{"prompt":"hi 5"}""", "prompt")]
    [InlineData("generate", """{"prompt":"aaaaaaaaaaaaaaaaa"}""", "prompt")]
    [InlineData("generate", """{"prompt":"a","temperature":-1}""", "temperature")]
    [InlineData("generate", """{"prompt":"a","temperature":2.5}""", "temperature")]
    [InlineData("generate", """{"prompt":"a","topK":-1}""", "topK")]
    [InlineData("generate", """{"prompt":"a","topK":29}""", "topK")]
    [InlineData("generate", """{"prompt":"a","steps":0}""", "steps")]
    [InlineData("generate", """{"prompt":"a","steps":65}""", "steps")]
    public async Task InvalidInput_Returns400WithProblemDetailsNamingTheField(string endpoint, string json, string field)
    {
        var response = await _client.PostAsync($"/api/{endpoint}", new StringContent(json, System.Text.Encoding.UTF8, "application/json"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("application/problem+json", response.Content.Headers.ContentType?.MediaType);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        Assert.Equal(400, doc.RootElement.GetProperty("status").GetInt32());
        var errors = doc.RootElement.GetProperty("errors");
        Assert.True(errors.TryGetProperty(field, out var messages), $"errors should name '{field}'");
        Assert.False(string.IsNullOrWhiteSpace(messages[0].GetString()));
    }

    [Fact]
    public async Task UnknownCharacterMessageNamesTheCharacterAndIndex()
    {
        var response = await _client.PostAsJsonAsync("/api/forward", new ForwardRequest("ab!"));

        var text = await response.Content.ReadAsStringAsync();
        Assert.Contains("'!'", text);
        Assert.Contains("index 2", text);
    }

    // Criterion 2
    [Fact]
    public void Startup_MissingWeightsFileFailsWithAClearMessage()
    {
        using var factory = ApiFactory.WithWeightsPath(Path.Combine(Path.GetTempPath(), "does-not-exist", "weights.json"));

        var e = Record.Exception(() => factory.CreateClient());

        Assert.NotNull(e);
        Assert.Contains("Weights file not found", e.ToString());
        Assert.Contains("init-weights", e.ToString());
    }

    [Fact]
    public void Startup_WeightsThatDoNotMatchTheConfigFailWithAClearMessage()
    {
        var path = Path.Combine(Path.GetTempPath(), "llm-bad-weights-" + Guid.NewGuid().ToString("N") + ".json");
        var small = ModelWeights.CreateRandom(new ModelConfig(28, 8, 16, 2, 16), seed: 1);
        File.WriteAllText(path, small.ToJson());
        try
        {
            using var factory = ApiFactory.WithWeightsPath(path);

            var e = Record.Exception(() => factory.CreateClient());

            Assert.NotNull(e);
            Assert.Contains("does not match the model config", e.ToString());
        }
        finally
        {
            File.Delete(path);
        }
    }

    // Criterion 8
    [Fact]
    public void ApiSourceContainsNoModelMath()
    {
        var apiDir = FindApiProjectDirectory();
        var sources = Directory.EnumerateFiles(apiDir, "*.cs", SearchOption.AllDirectories)
            .Where(f => !f.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}")
                        && !f.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}"))
            .ToList();

        Assert.NotEmpty(sources);
        foreach (var file in sources)
        {
            var text = File.ReadAllText(file);
            Assert.DoesNotContain("TensorOps", text);
            Assert.DoesNotContain("MathF.", text);
        }
    }

    private async Task<List<GenerateStepDto>> GenerateAsync(GenerateRequest request)
    {
        var response = await _client.PostAsJsonAsync("/api/generate", request);
        response.EnsureSuccessStatusCode();
        var lines = (await response.Content.ReadAsStringAsync()).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        return lines.Select(l => JsonSerializer.Deserialize<GenerateStepDto>(l, JsonSerializerOptions.Web)!).ToList();
    }

    private static string FindApiProjectDirectory()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "tiny", "Llm.Api", "Llm.Api.csproj");
            if (File.Exists(candidate))
            {
                return Path.GetDirectoryName(candidate)!;
            }
        }

        throw new DirectoryNotFoundException("Could not find Llm.Api from the test output folder.");
    }
}
