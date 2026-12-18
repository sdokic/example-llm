using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Core.Model;
using Llm.Core.Tokenization;
using Llm.Core.Training;

namespace Llm.Api.Tests;

/// <summary>Case 055: POST /api/backward.</summary>
public sealed class BackwardApiTests : IClassFixture<ApiFactory>
{
    private readonly ApiFactory _factory;
    private readonly HttpClient _client;

    public BackwardApiTests(ApiFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private Task<HttpResponseMessage> Post(string json) =>
        _client.PostAsync("/api/backward", new StringContent(json, System.Text.Encoding.UTF8, "application/json"));

    private async Task<BackwardResponse> Ok(string json)
    {
        var response = await Post(json);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return (await response.Content.ReadFromJsonAsync<BackwardResponse>())!;
    }

    private static async Task<Dictionary<string, string[]>> Errors(HttpResponseMessage response)
    {
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        return doc.RootElement.GetProperty("errors").EnumerateObject()
            .ToDictionary(p => p.Name, p => p.Value.EnumerateArray().Select(m => m.GetString()!).ToArray());
    }

    [Fact]
    public async Task Returns_loss_positions_forward_trace_and_all_gradients_matching_core()
    {
        var r = await Ok("""{"text":"the cat "}""");
        var window = new CharTokenizer().Encode("the cat ");
        var expected = Backward.Inspect(_factory.Weights, window);

        Assert.Equal(window, r.Tokens);
        Assert.Equal(window[1..], r.Targets);
        Assert.Equal(7, r.Positions.Count);
        Assert.Equal(expected.MeanLoss, r.MeanLoss);
        Assert.Equal(window[..^1], r.Forward.Tokens);
        Assert.Equal("t", r.Positions[0].Prefix);
        Assert.Equal("the cat", r.Positions[6].Prefix);
        Assert.Equal(" ", r.Positions[6].TargetText);
        Assert.Equal(1f, r.Positions[6].TargetIndicator[r.Positions[6].Target]);
        Assert.Equal(28, r.Positions[0].TargetIndicator.Length);
        Assert.Equal(r.Positions.Average(p => p.Loss), r.MeanLoss, 5);
        Assert.Null(r.Nudge);

        Assert.Equal(r.Forward.Trace.Select(t => t.Name), r.ActivationGradients.Select(t => t.Name));
        foreach (var (f, g) in r.Forward.Trace.Zip(r.ActivationGradients))
        {
            Assert.Equal(f.Shape, g.Shape);
            Assert.Equal(expected.ActivationGradients[g.Name].Data, g.Values);
        }

        Assert.Equal(_factory.Weights.Spec.Parameters.Select(p => p.Name), r.ParameterGradients.Select(t => t.Name));
        foreach (var (p, g) in _factory.Weights.Spec.Parameters.Zip(r.ParameterGradients))
        {
            Assert.Equal(p.Shape, g.Shape);
            Assert.Equal(expected.ParameterGradients[p.Name].Data, g.Values);
        }
    }

    [Fact]
    public async Task Accepts_the_shortest_and_the_longest_window()
    {
        var shortest = await Ok("""{"text":"ab"}""");
        Assert.Single(shortest.Positions);

        var model = (await _client.GetFromJsonAsync<ModelResponse>("/api/model"))!;
        var b = model.Capabilities.Backward;
        Assert.Equal(2, b.MinTextLength);
        Assert.Equal(model.Config.ContextLength + 1, b.MaxTextLength);
        var longest = await Ok($$"""{"text":"{{new string('a', b.MaxTextLength)}}"}""");
        Assert.Equal(model.Config.ContextLength, longest.Positions.Count);

        Assert.Contains("text", await Errors(await Post("""{"text":"a"}""")));
        Assert.Contains("text", await Errors(await Post($$"""{"text":"{{new string('a', b.MaxTextLength + 1)}}"}""")));
    }

    [Fact]
    public async Task Repeated_requests_are_identical()
    {
        var a = await (await Post("""{"text":"the cat sat."}""")).Content.ReadAsStringAsync();
        var b = await (await Post("""{"text":"the cat sat."}""")).Content.ReadAsStringAsync();
        Assert.Equal(a, b);
    }

    [Fact]
    public async Task Nudge_returns_old_new_predicted_and_actual_values_and_changes_nothing_on_the_server()
    {
        var weightsBefore = await (await _client.GetAsync("/api/weights")).Content.ReadAsStringAsync();
        var fileBefore = await File.ReadAllTextAsync(_factory.WeightsPath);

        var baseline = await Ok("""{"text":"the cat "}""");
        var r = await Ok("""{"text":"the cat ","nudge":{"tensor":"block0.ffn.w1","index":3,"step":-0.001}}""");

        Assert.NotNull(r.Nudge);
        var n = r.Nudge;
        Assert.Equal("block0.ffn.w1", n.Tensor);
        Assert.Equal(3, n.Index);
        Assert.Equal(_factory.Weights.Get("block0.ffn.w1").Data[3], n.OldValue);
        Assert.Equal(n.OldValue - 0.001f, n.NewValue);
        Assert.Equal(baseline.ParameterGradients.Single(g => g.Name == "block0.ffn.w1").Values[3], n.Gradient);
        Assert.Equal((double)n.Gradient * n.Step, n.PredictedChange, 12);
        Assert.Equal(n.LossAfter - n.LossBefore, n.ActualChange, 12);
        Assert.Equal(baseline.MeanLoss, n.LossBefore, 5);

        // The baseline trace and gradients describe the original model even when a nudge is requested.
        Assert.Equal(baseline.MeanLoss, r.MeanLoss);
        Assert.Equal(baseline.Forward.Trace.Select(t => t.Values), r.Forward.Trace.Select(t => t.Values));

        Assert.Equal(weightsBefore, await (await _client.GetAsync("/api/weights")).Content.ReadAsStringAsync());
        Assert.Equal(fileBefore, await File.ReadAllTextAsync(_factory.WeightsPath));
    }

    [Fact]
    public async Task Omitted_step_uses_the_published_default_and_positive_steps_work()
    {
        var model = (await _client.GetFromJsonAsync<ModelResponse>("/api/model"))!;
        var step = model.Capabilities.Backward.Step;
        var withDefault = await Ok("""{"text":"the cat ","nudge":{"tensor":"tok_emb","index":5}}""");
        Assert.Equal((float)step.Default!.Value, withDefault.Nudge!.Step);

        var positive = await Ok("""{"text":"the cat ","nudge":{"tensor":"tok_emb","index":5,"step":0.01}}""");
        Assert.Equal(0.01f, positive.Nudge!.Step);
        Assert.Equal(positive.Nudge.OldValue + 0.01f, positive.Nudge.NewValue);
    }

    [Fact]
    public async Task Advertised_step_limits_agree_with_the_validator_at_each_boundary()
    {
        var model = (await _client.GetFromJsonAsync<ModelResponse>("/api/model"))!;
        var b = model.Capabilities.Backward;
        Assert.True(b.StepNonZero);

        string Body(double step) => "{\"text\":\"the cat \",\"nudge\":{\"tensor\":\"tok_emb\",\"index\":0,\"step\":"
                                    + step.ToString(System.Globalization.CultureInfo.InvariantCulture) + "}}";

        Assert.Equal(HttpStatusCode.OK, (await Post(Body(b.Step.Min))).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await Post(Body(b.Step.Max))).StatusCode);
        Assert.Contains("nudge.step", await Errors(await Post(Body(b.Step.Max + 0.01))));
        Assert.Contains("nudge.step", await Errors(await Post(Body(b.Step.Min - 0.01))));
        Assert.Contains("nudge.step", await Errors(await Post(Body(0))));
    }

    [Fact]
    public async Task Reports_every_independent_error_together()
    {
        var errors = await Errors(await Post("""{"text":"Hi!","nudge":{"tensor":"nope","step":0}}"""));
        Assert.Contains("text", errors.Keys);
        Assert.Contains("nudge.tensor", errors.Keys);
        Assert.Contains("nudge.index", errors.Keys);
        Assert.Contains("nudge.step", errors.Keys);

        var indexErrors = await Errors(await Post("""{"text":"the cat ","nudge":{"tensor":"ln_f.gain","index":8}}"""));
        Assert.Equal(["nudge.index"], indexErrors.Keys.ToArray());
        Assert.Contains("nudge.index", await Errors(await Post("""{"text":"the cat ","nudge":{"tensor":"ln_f.gain","index":-1}}""")));

        Assert.Contains("text", await Errors(await Post("""{"nudge":{"tensor":"tok_emb","index":0}}""")));
        Assert.Contains("text", await Errors(await Post("""{"text":""}""")));
    }

    [Fact]
    public async Task Null_nudge_means_trace_only()
    {
        var r = await Ok("""{"text":"the cat ","nudge":null}""");
        Assert.Null(r.Nudge);
    }
}
