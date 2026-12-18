using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;
using Microsoft.Extensions.DependencyInjection;

namespace Llm.Api.Tests;

/// <summary>Case 014: the opt-in version 2 lifecycle stream and the unchanged legacy stream.</summary>
public sealed class GenerateStreamTests : IClassFixture<ApiFactory>
{
    private readonly ApiFactory _factory;
    private readonly HttpClient _client;

    public GenerateStreamTests(ApiFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private static async Task<List<JsonElement>> Records(HttpResponseMessage response)
    {
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var text = await response.Content.ReadAsStringAsync();
        return text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => JsonDocument.Parse(l).RootElement.Clone()).ToList();
    }

    private static StringContent Json(string json) => new(json, Encoding.UTF8, "application/json");

    private async Task<List<JsonElement>> Run(string json, HttpClient? client = null) =>
        await Records(await (client ?? _client).PostAsync("/api/generate", Json(json)));

    [Fact]
    public async Task OmittedAndExplicitVersionOneKeepTheStepOnlyShape()
    {
        var omitted = await Run("""{"prompt":"the ","seed":3,"steps":4}""");
        var one = await Run("""{"prompt":"the ","seed":3,"steps":4,"streamVersion":1}""");

        Assert.Equal(4, omitted.Count);
        Assert.All(omitted, r => Assert.False(r.TryGetProperty("type", out _)));
        Assert.Equal(omitted.Select(r => r.ToString()), one.Select(r => r.ToString()));
    }

    [Fact]
    public async Task VersionTwoSendsStartedStepsAndExactlyOneCompleted()
    {
        var records = await Run("""{"prompt":"the ","seed":3,"steps":5,"streamVersion":2}""");

        Assert.Equal(["started", "step", "step", "step", "step", "step", "completed"], records.Select(r => r.GetProperty("type").GetString()));
        Assert.Equal(2, records[0].GetProperty("streamVersion").GetInt32());
        Assert.Equal(5, records[0].GetProperty("totalSteps").GetInt32());
        Assert.Equal(16, records[0].GetProperty("contextLength").GetInt32());
        Assert.Equal(Enumerable.Range(0, 5), records.Skip(1).Take(5).Select(r => r.GetProperty("step").GetInt32()));
        Assert.Equal(5, records[^1].GetProperty("generatedSteps").GetInt32());
        Assert.Equal("steps", records[^1].GetProperty("finishReason").GetString());
    }

    [Fact]
    public async Task VersionsGiveTheSameTokensAndProbabilitiesAcrossAShiftedWindow()
    {
        const string head = """{"prompt":"the cat sat. th","temperature":0.9,"seed":11,"steps":24""";
        var legacy = await Run(head + "}");
        var v2 = (await Run(head + ""","streamVersion":2}""")).Where(r => r.GetProperty("type").GetString() == "step").ToList();

        Assert.Equal(24, v2.Count);
        Assert.Contains(v2, r => r.GetProperty("contextStart").GetInt32() > 0);
        foreach (var (a, b) in legacy.Zip(v2))
        {
            Assert.Equal(a.GetProperty("token").GetInt32(), b.GetProperty("token").GetInt32());
            Assert.Equal(a.GetProperty("contextStart").GetInt32(), b.GetProperty("contextStart").GetInt32());
            Assert.Equal(a.GetProperty("probabilities").ToString(), b.GetProperty("probabilities").ToString());
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    [InlineData(-1)]
    public async Task UnsupportedVersionIsAValidationProblemBeforeStreaming(int version)
    {
        var response = await _client.PostAsJsonAsync("/api/generate", new GenerateRequest("a", null, null, null, 2, version));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        Assert.True(doc.RootElement.GetProperty("errors").TryGetProperty("streamVersion", out _));
    }

    [Fact]
    public async Task ComputationFailureAfterSomeTokensEndsWithAnErrorRecordAndNoCompletion()
    {
        using var factory = _factory.WithWebHostBuilder(b => b.ConfigureServices(s => s.AddSingleton<GenerationSource>(Failing)));
        var records = await Run("""{"prompt":"the ","seed":3,"steps":6,"streamVersion":2}""", factory.CreateClient());

        Assert.Equal(["started", "step", "step", "error"], records.Select(r => r.GetProperty("type").GetString()));
        var error = records[^1];
        Assert.Equal("generation_failed", error.GetProperty("code").GetString());
        Assert.DoesNotContain("secret", error.GetProperty("message").GetString());
    }

    private static IEnumerable<GenerationStep> Failing(
        Transformer model, ITokenizer tokenizer, string prompt, int steps, float temperature, int topK, long seed, CancellationToken ct)
    {
        var count = 0;
        foreach (var step in Sampler.Generate(model, tokenizer, prompt, steps, temperature, topK, seed, ct))
        {
            if (count++ == 2)
            {
                throw new InvalidOperationException("secret detail");
            }

            yield return step;
        }
    }

    [Fact]
    public async Task ClientDisconnectBeforeTheEndNeverReceivesACompletedRecord()
    {
        using var factory = _factory.WithWebHostBuilder(b => b.ConfigureServices(s => s.AddSingleton<GenerationSource>(
            (model, tok, prompt, steps, t, k, seed, ct) => Slow(ct))));
        using var client = factory.CreateClient();
        using var request = new HttpRequestMessage(HttpMethod.Post, "/api/generate") { Content = Json("""{"prompt":"a","steps":3,"streamVersion":2}""") };
        using var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync());
        var lines = new List<string?> { await reader.ReadLineAsync(), await reader.ReadLineAsync() };

        Assert.Contains("\"started\"", lines[0]);
        Assert.Contains("\"step\"", lines[1]);
        Assert.DoesNotContain(lines, l => l!.Contains("completed"));
    }

    private static IEnumerable<GenerationStep> Slow(CancellationToken ct)
    {
        yield return new GenerationStep(1, "b", new float[28], 0);
        ct.WaitHandle.WaitOne(TimeSpan.FromSeconds(2));
        ct.ThrowIfCancellationRequested();
        yield return new GenerationStep(2, "c", new float[28], 0);
    }
}
