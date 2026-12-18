using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Api.Endpoints;
using Microsoft.AspNetCore.Http.Connections;
using Microsoft.AspNetCore.SignalR;
using Microsoft.AspNetCore.SignalR.Client;

namespace Llm.Api.Tests;

public sealed class ValidationTests : IClassFixture<ApiFactory>
{
    private readonly ApiFactory _factory;
    private readonly HttpClient _client;

    public ValidationTests(ApiFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private async Task<HttpResponseMessage> Generate(string json) =>
        await _client.PostAsync("/api/generate", new StringContent(json, System.Text.Encoding.UTF8, "application/json"));

    private static async Task<Dictionary<string, string[]>> Errors(HttpResponseMessage response)
    {
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        return doc.RootElement.GetProperty("errors").EnumerateObject()
            .ToDictionary(p => p.Name, p => p.Value.EnumerateArray().Select(m => m.GetString()!).ToArray());
    }

    [Fact]
    public async Task Model_publishes_limits_and_defaults()
    {
        var model = await _client.GetFromJsonAsync<ModelResponse>("/api/model");
        var c = model!.Capabilities;

        Assert.Equal(2, c.Generation.Temperature.Max);
        Assert.Equal(0, c.Generation.Temperature.Min);
        Assert.False(c.Generation.Temperature.MinExclusive);
        Assert.Equal(model.Config.VocabSize, c.Generation.TopK.Max);
        Assert.Null(c.Generation.TopK.Default);
        Assert.Equal(GenerateEndpoints.MaxSteps, c.Generation.Steps.Max);
        Assert.Equal(0, c.Generation.DefaultSeed);
        Assert.True(c.Training.LearningRate.MinExclusive);
        Assert.Equal(1, c.Training.LearningRate.Max);
        Assert.Equal(ExperimentEndpoints.MaxModifications, c.Experiment.MaxModifications);
    }

    [Fact]
    public async Task Advertised_generation_limits_agree_with_the_validator_at_each_boundary()
    {
        var model = (await _client.GetFromJsonAsync<ModelResponse>("/api/model"))!;
        var g = model.Capabilities.Generation;

        Assert.Equal(HttpStatusCode.OK, (await Generate($$"""{"prompt":"the ","temperature":{{g.Temperature.Min}},"steps":1}""")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await Generate($$"""{"prompt":"the ","temperature":{{g.Temperature.Max}},"steps":{{g.Steps.Max}},"topK":{{g.TopK.Max}}}""")).StatusCode);
        Assert.Contains("temperature", await Errors(await Generate($$"""{"prompt":"the ","temperature":{{g.Temperature.Max + 0.01}}}""")));
        Assert.Contains("steps", await Errors(await Generate($$"""{"prompt":"the ","steps":{{g.Steps.Max + 1}}}""")));
        Assert.Contains("steps", await Errors(await Generate("""{"prompt":"the ","steps":0}""")));
        Assert.Contains("topK", await Errors(await Generate($$"""{"prompt":"the ","topK":{{g.TopK.Max + 1}}}""")));
        // top-k 0 is still accepted as "no limit"
        Assert.Equal(HttpStatusCode.OK, (await Generate("""{"prompt":"the ","topK":0,"steps":1}""")).StatusCode);
    }

    [Fact]
    public async Task Generate_reports_every_independent_error()
    {
        var errors = await Errors(await Generate("""{"prompt":"the!","temperature":3,"topK":99,"steps":0}"""));

        Assert.Equal(["prompt", "steps", "temperature", "topK"], errors.Keys.Order().ToArray());
    }

    [Fact]
    public async Task Experiment_keeps_nested_field_paths_for_several_modifications()
    {
        var json = """{"text":"the cat","modifications":[{"kind":"ablateHead","head":9},{"kind":"swapToken","position":99,"character":"!"},{"kind":"ablateHead","head":0}]}""";
        var response = await _client.PostAsync("/api/experiment", new StringContent(json, System.Text.Encoding.UTF8, "application/json"));
        var errors = await Errors(response);

        Assert.Contains("modifications[0].head", errors.Keys);
        Assert.Contains("modifications[1].position", errors.Keys);
        Assert.DoesNotContain(errors.Keys, k => k.StartsWith("modifications[2]"));
    }

    private static HubConnection Connect(ApiFactory factory) =>
        new HubConnectionBuilder()
            .WithUrl(new Uri(factory.Server.BaseAddress, "/hubs/training"),
                o =>
                {
                    o.HttpMessageHandlerFactory = _ => factory.Server.CreateHandler();
                    o.Transports = HttpTransportType.LongPolling;
                })
            .Build();

    [Fact]
    public async Task Training_validation_failure_carries_every_field_in_a_versioned_envelope()
    {
        await using var connection = Connect(_factory);
        await connection.StartAsync();
        var request = new TrainRequest(null, 0, 0f, 100, 2.0, 5);

        var e = await Assert.ThrowsAnyAsync<HubException>(async () =>
        {
            await foreach (var _ in connection.StreamAsync<TrainingEvent>("Train", request)) { }
        });

        var start = e.Message.IndexOf('{');
        using var doc = JsonDocument.Parse(e.Message[start..]);
        var root = doc.RootElement;
        Assert.Equal("validation", root.GetProperty("kind").GetString());
        Assert.Equal(1, root.GetProperty("version").GetInt32());
        var fields = root.GetProperty("errors").EnumerateObject().Select(p => p.Name).Order().ToArray();
        Assert.Equal(["anyStartFraction", "batchSize", "learningRate", "reportEvery", "steps"], fields);
        Assert.Contains("learningRate must be above 0", e.Message);
    }
}
