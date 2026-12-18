using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Core.Model;
using Llm.Core.Tokenization;

namespace Llm.Api.Tests;

public sealed class ExperimentApiTests : IClassFixture<ApiFactory>
{
    private const string Text = "the cat sat.";
    private readonly ApiFactory _factory;
    private readonly HttpClient _client;

    public ExperimentApiTests(ApiFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private static ModificationDto Ablate(int head) => new("ablateHead", head, null, null, null, null, null);

    private static ModificationDto Edit(string tensor, int index, float value) => new("editWeight", null, tensor, index, value, null, null);

    private static ModificationDto Swap(int position, string character) => new("swapToken", null, null, null, null, position, character);

    private async Task<ExperimentResponse> RunAsync(string text, params ModificationDto[] mods)
    {
        var response = await _client.PostAsJsonAsync("/api/experiment", new ExperimentRequest(text, mods));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return (await response.Content.ReadFromJsonAsync<ExperimentResponse>())!;
    }

    private static void AssertSameAsCore(ForwardResponse actual, Transformer model, string text, ForwardOptions? options = null)
    {
        var tokens = new CharTokenizer().Encode(text);
        var trace = new ForwardTrace();
        model.Forward(tokens, trace, options);
        Assert.Equal(tokens, actual.Tokens);
        Assert.Equal(trace.Entries.Select(e => e.Key), actual.Trace.Select(t => t.Name));
        foreach (var (entry, dto) in trace.Entries.Zip(actual.Trace))
        {
            Assert.Equal(entry.Value.Shape, dto.Shape);
            Assert.Equal(entry.Value.Data, dto.Values);
        }
    }

    // Criterion 4: baseline equals /api/forward
    [Fact]
    public async Task Baseline_EqualsWhatForwardReturns()
    {
        var experiment = await RunAsync(Text, Ablate(0));
        var forward = await (await _client.PostAsJsonAsync("/api/forward", new ForwardRequest(Text))).Content
            .ReadFromJsonAsync<ForwardResponse>();

        Assert.NotNull(forward);
        Assert.Equal(forward.Tokens, experiment.Baseline.Tokens);
        Assert.Equal(forward.TokenTexts, experiment.Baseline.TokenTexts);
        Assert.Equal(forward.Trace.Select(t => t.Name), experiment.Baseline.Trace.Select(t => t.Name));
        foreach (var (a, b) in forward.Trace.Zip(experiment.Baseline.Trace))
        {
            Assert.Equal(a.Values, b.Values);
        }
    }

    // Criterion 4: one test per kind, compared with a direct Llm.Core run
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public async Task AblateHead_MatchesLlmCoreWithThatHeadAblated(int head)
    {
        var result = await RunAsync(Text, Ablate(head));

        var options = new ForwardOptions { AblatedHeads = new HashSet<int> { head } };
        AssertSameAsCore(result.Modified, new Transformer(_factory.Weights), Text, options);
        Assert.All(result.Modified.Trace.Single(t => t.Name == $"block0.attn.head{head}.output").Values, v => Assert.Equal(0f, v));
        Assert.NotEqual(
            result.Baseline.Trace.Single(t => t.Name == "probabilities").Values,
            result.Modified.Trace.Single(t => t.Name == "probabilities").Values);
    }

    [Fact]
    public async Task EditWeight_MatchesLlmCoreWithTheEditedCopy()
    {
        var result = await RunAsync(Text, Edit("block0.ffn.w1", 5, 2.5f));

        AssertSameAsCore(result.Modified, new Transformer(_factory.Weights.WithValue("block0.ffn.w1", 5, 2.5f)), Text);
        AssertSameAsCore(result.Baseline, new Transformer(_factory.Weights), Text);
    }

    [Fact]
    public async Task SwapToken_RunsTheModifiedTextAndKeepsTheBaselineText()
    {
        var result = await RunAsync(Text, Swap(4, "d"));

        const string swapped = "the dat sat.";
        AssertSameAsCore(result.Modified, new Transformer(_factory.Weights), swapped);
        AssertSameAsCore(result.Baseline, new Transformer(_factory.Weights), Text);
        Assert.Equal("d", result.Modified.TokenTexts[4]);
        Assert.Equal("c", result.Baseline.TokenTexts[4]);
    }

    [Fact]
    public async Task CombinedModifications_AreAllApplied()
    {
        var result = await RunAsync(Text, Ablate(1), Edit("tok_emb", 3, -1f), Swap(0, "a"));

        var options = new ForwardOptions { AblatedHeads = new HashSet<int> { 1 } };
        AssertSameAsCore(result.Modified, new Transformer(_factory.Weights.WithValue("tok_emb", 3, -1f)), "ahe cat sat.", options);
    }

    // Criterion 4: the loaded model is untouched
    [Fact]
    public async Task TheLoadedModelIsUnchangedAfterExperiments()
    {
        var weightsBefore = await _client.GetStringAsync("/api/weights");
        var forwardBefore = await (await _client.PostAsJsonAsync("/api/forward", new ForwardRequest(Text))).Content.ReadAsStringAsync();

        await RunAsync(Text, Ablate(0), Edit("block0.attn.wq", 0, 9f), Edit("tok_emb", 0, 9f), Swap(1, "z"));
        await RunAsync(Text, Edit("block0.attn.wq", 0, -9f));

        Assert.Equal(weightsBefore, await _client.GetStringAsync("/api/weights"));
        Assert.Equal(forwardBefore, await (await _client.PostAsJsonAsync("/api/forward", new ForwardRequest(Text))).Content.ReadAsStringAsync());
    }

    // Criterion 5: limits and rejections, with the field named in ProblemDetails
    [Theory]
    [InlineData("""{"text":"","modifications":[{"kind":"ablateHead","head":0}]}""", "text")]
    [InlineData("""{"modifications":[{"kind":"ablateHead","head":0}]}""", "text")]
    [InlineData("""{"text":"Hi!","modifications":[{"kind":"ablateHead","head":0}]}""", "text")]
    [InlineData("""{"text":"aaaaaaaaaaaaaaaaa","modifications":[{"kind":"ablateHead","head":0}]}""", "text")]
    [InlineData("""{"text":"abc"}""", "modifications")]
    [InlineData("""{"text":"abc","modifications":[]}""", "modifications")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"nope"}]}""", "modifications[0].kind")]
    [InlineData("""{"text":"abc","modifications":[{}]}""", "modifications[0].kind")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"ablateHead"}]}""", "modifications[0].head")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"ablateHead","head":2}]}""", "modifications[0].head")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"ablateHead","head":-1}]}""", "modifications[0].head")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"editWeight","tensor":"nope","index":0,"value":1}]}""", "modifications[0].tensor")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"editWeight","tensor":"block0.attn.wq","value":1}]}""", "modifications[0].index")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"editWeight","tensor":"block0.attn.wq","index":64,"value":1}]}""", "modifications[0].index")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"editWeight","tensor":"block0.attn.wq","index":-1,"value":1}]}""", "modifications[0].index")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"editWeight","tensor":"block0.attn.wq","index":0}]}""", "modifications[0].value")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"swapToken","character":"x"}]}""", "modifications[0].position")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"swapToken","position":3,"character":"x"}]}""", "modifications[0].position")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"swapToken","position":-1,"character":"x"}]}""", "modifications[0].position")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"swapToken","position":0,"character":"!"}]}""", "modifications[0].character")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"swapToken","position":0,"character":"xy"}]}""", "modifications[0].character")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"swapToken","position":0}]}""", "modifications[0].character")]
    public async Task InvalidInput_Returns400NamingTheField(string json, string field)
    {
        var response = await Post(json);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("application/problem+json", response.Content.Headers.ContentType?.MediaType);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        Assert.Equal(400, doc.RootElement.GetProperty("status").GetInt32());
        var errors = doc.RootElement.GetProperty("errors");
        Assert.True(errors.TryGetProperty(field, out var messages), $"errors should name '{field}' but had: {errors}");
        Assert.False(string.IsNullOrWhiteSpace(messages[0].GetString()));
    }

    [Theory]
    [InlineData("""{"text":"abc","modifications":[{"kind":"ablateHead","head":0},{"kind":"ablateHead","head":0}]}""", "modifications[1].head")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"editWeight","tensor":"tok_emb","index":2,"value":1},{"kind":"editWeight","tensor":"tok_emb","index":2,"value":3}]}""", "modifications[1].index")]
    [InlineData("""{"text":"abc","modifications":[{"kind":"swapToken","position":1,"character":"x"},{"kind":"swapToken","position":1,"character":"y"}]}""", "modifications[1].position")]
    public async Task TheSameModificationTwice_IsRejected(string json, string field)
    {
        var response = await Post(json);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        var text = await response.Content.ReadAsStringAsync();
        Assert.Contains(field, text);
        Assert.Contains("already", text);
    }

    [Fact]
    public async Task MoreThanTheLimit_IsRejected()
    {
        var mods = string.Join(",", Enumerable.Range(0, 9).Select(i => $$"""{"kind":"editWeight","tensor":"tok_emb","index":{{i}},"value":1}"""));
        var response = await Post($$"""{"text":"abc","modifications":[{{mods}}]}""");

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("At most 8", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task EightModifications_AreAccepted()
    {
        var mods = Enumerable.Range(0, 8).Select(i => Edit("tok_emb", i, 0.1f)).ToArray();
        var result = await RunAsync("abc", mods);
        Assert.Equal(3, result.Modified.Tokens.Length);
    }

    [Fact]
    public async Task SeveralProblemsAreReportedTogether()
    {
        var response = await Post("""{"text":"abc","modifications":[{"kind":"ablateHead","head":9},{"kind":"swapToken","position":0,"character":"!"}]}""");

        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        var errors = doc.RootElement.GetProperty("errors");
        Assert.True(errors.TryGetProperty("modifications[0].head", out _));
        Assert.True(errors.TryGetProperty("modifications[1].character", out _));
    }

    [Fact]
    public async Task ModifiedTokenTextsAndPositionsFollowTheSwap()
    {
        var result = await RunAsync("ab", Swap(1, "z"));
        Assert.Equal(["a", "b"], result.Baseline.TokenTexts);
        Assert.Equal(["a", "z"], result.Modified.TokenTexts);
    }

    private Task<HttpResponseMessage> Post(string json) =>
        _client.PostAsync("/api/experiment", new StringContent(json, Encoding.UTF8, "application/json"));
}
