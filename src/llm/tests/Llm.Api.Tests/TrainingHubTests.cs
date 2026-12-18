using System.Net.Http.Json;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Api.Training;
using Llm.Core.Model;
using Llm.Core.Tokenization;
using Llm.Trainer.Corpus;
using Llm.Trainer.Training;
using Microsoft.AspNetCore.Http.Connections;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.SignalR;
using Microsoft.AspNetCore.SignalR.Client;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace Llm.Api.Tests;

public sealed partial class TrainingHubTests : IClassFixture<ApiFactory>
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(20);
    private readonly ApiFactory _factory;

    public TrainingHubTests(ApiFactory factory) => _factory = factory;

    private static TrainRequest Small(int steps = 100, int reportEvery = 50, long? seed = null) =>
        new(seed, steps, null, null, null, reportEvery);

    private static HubConnection Connect(WebApplicationFactory<Program> host)
    {
        var connection = new HubConnectionBuilder()
            .WithUrl(new Uri(host.Server.BaseAddress, "/hubs/training"), o =>
            {
                o.HttpMessageHandlerFactory = _ => host.Server.CreateHandler();
                o.Transports = HttpTransportType.LongPolling;
            })
            .Build();
        return connection;
    }

    private static async Task<List<TrainingEvent>> Collect(HubConnection connection, TrainRequest request, CancellationToken ct = default)
    {
        if (connection.State == HubConnectionState.Disconnected)
        {
            await connection.StartAsync(ct);
        }

        var events = new List<TrainingEvent>();
        await foreach (var e in connection.StreamAsync<TrainingEvent>("Train", request, ct))
        {
            events.Add(e);
        }

        return events;
    }

    private static async Task<HubException> Fails(HubConnection connection, TrainRequest request)
    {
        var e = await Assert.ThrowsAnyAsync<HubException>(() => Collect(connection, request));
        return e;
    }

    [Fact]
    public void Training_errors_can_be_logged_without_access_to_the_Windows_event_log()
    {
        var providers = _factory.Services.GetServices<ILoggerProvider>().ToArray();
        Assert.NotEmpty(providers);
        Assert.DoesNotContain(providers, p => p.GetType().FullName ==
            "Microsoft.Extensions.Logging.EventLog.EventLogLoggerProvider");
        _factory.Services.GetRequiredService<ILogger<TrainingHubTests>>()
            .LogError(new HubException("steps must be at least 1."), "Training request failed");
    }

    /// <summary>Waits until a new run can start, which shows the slot of the previous one was released.</summary>
    private static async Task WaitUntilFree(HubConnection connection)
    {
        var deadline = DateTime.UtcNow + Timeout;
        while (true)
        {
            try
            {
                await Collect(connection, Small(10, 10));
                return;
            }
            catch (HubException e) when (e.Message.Contains("already in progress") && DateTime.UtcNow < deadline)
            {
                await Task.Delay(50);
            }
        }
    }

    // Criteria 2, 3
    [Fact]
    public async Task A_run_streams_started_then_progress_at_0_every_interval_and_the_last_step_then_completed()
    {
        await using var connection = Connect(_factory);

        var events = await Collect(connection, Small(steps: 120, reportEvery: 50));

        Assert.Equal(["started", "progress", "progress", "progress", "progress", "completed"], events.Select(e => e.Type));
        Assert.Equal([0, 50, 100, 120], events.Where(e => e.Type == "progress").Select(e => e.Step));
        var started = events[0];
        Assert.Equal(120, started.TotalSteps);
        Assert.Equal(ParameterSpec.For(ModelConfig.Default).TotalCount, started.ParameterCount);
        Assert.True(started.TrainingSentences > started.ValidationSentences);
        Assert.True(started.ValidationSentences > 0);
        Assert.Equal((float)Math.Log(28), started.UniformLoss);
        var progress = events.Where(e => e.Type == "progress").ToList();
        Assert.True(progress[0].TrainingLoss > progress[^1].TrainingLoss);
        Assert.All(progress, e =>
        {
            Assert.NotNull(e.BatchLoss);
            Assert.NotNull(e.ValidationLoss);
        });
        var completed = events[^1];
        Assert.Equal(120, completed.Step);
        Assert.Equal(progress[^1].TrainingLoss, completed.TrainingLoss);
        Assert.Equal(progress[^1].ValidationLoss, completed.ValidationLoss);
    }

    [Fact]
    public async Task Every_progress_has_all_tensors_with_the_names_and_shapes_of_api_weights_and_a_sample_of_vocabulary_characters()
    {
        await using var connection = Connect(_factory);
        var served = (await _factory.CreateClient().GetFromJsonAsync<WeightsResponse>("/api/weights"))!.Tensors;

        var events = await Collect(connection, Small(steps: 20, reportEvery: 10));

        foreach (var e in events.Where(e => e.Type == "progress"))
        {
            Assert.Equal(served.Select(t => t.Name), e.Tensors!.Select(t => t.Name));
            Assert.Equal(served.Select(t => t.Shape), e.Tensors!.Select(t => t.Shape));
            Assert.Equal(ParameterSpec.For(ModelConfig.Default).TotalCount, e.Tensors!.Sum(t => t.Values.Length));
            Assert.Equal(16, e.Tensors!.Count);
            Assert.Equal(TrainingSession.SamplePrompt.Length + TrainingSession.SampleLength, e.Sample!.Length);
            Assert.StartsWith(TrainingSession.SamplePrompt, e.Sample);
            Assert.All(e.Sample, c => Assert.Contains(c, CharTokenizer.Vocabulary));
        }

        // The events do not share arrays: the live weights were copied.
        var progress = events.Where(e => e.Type == "progress").ToList();
        Assert.NotEqual(progress[0].Tensors![1].Values, progress[1].Tensors![1].Values);
    }

    [Fact]
    public async Task Events_other_than_progress_have_no_weights_and_the_json_is_camel_case()
    {
        await using var connection = Connect(_factory);
        var raw = new List<JsonElement>();
        await connection.StartAsync();
        await foreach (var e in connection.StreamAsync<JsonElement>("Train", Small(10, 10)))
        {
            raw.Add(e);
        }

        Assert.Equal("started", raw[0].GetProperty("type").GetString());
        Assert.True(raw[0].TryGetProperty("totalSteps", out _));
        Assert.True(raw[1].TryGetProperty("tensors", out var tensors));
        Assert.True(tensors[0].TryGetProperty("values", out _));
        Assert.True(raw[1].TryGetProperty("batchLoss", out _));
        Assert.Equal("completed", raw[^1].GetProperty("type").GetString());
    }

    // Criterion 4
    [Fact]
    public async Task The_same_request_gives_the_same_events_and_another_seed_gives_other_ones()
    {
        await using var connection = Connect(_factory);

        var first = await Collect(connection, Small(60, 20, seed: 5));
        var second = await Collect(connection, Small(60, 20, seed: 5));
        var other = await Collect(connection, Small(60, 20, seed: 6));

        Assert.Equal(Serialize(first), Serialize(second));
        Assert.NotEqual(Serialize(first), Serialize(other));
    }

    [Fact]
    public async Task The_last_progress_equals_what_the_trainer_returns_for_the_same_options()
    {
        await using var connection = Connect(_factory);
        var request = Small(40, 20, seed: 9);

        var events = await Collect(connection, request);

        var tokenizer = new CharTokenizer();
        var (training, validation) = CorpusData.Load(_factory.CorpusPath, tokenizer).Split(0.1, tokenizer);
        var expected = TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Seed = 9, Steps = 40, LogEvery = 20 });
        var last = events.Last(e => e.Type == "progress");
        Assert.Equal(expected.Weights.Spec.Parameters.Select(p => p.Name), last.Tensors!.Select(t => t.Name));
        foreach (var tensor in last.Tensors!)
        {
            Assert.Equal(expected.Weights.Get(tensor.Name).Data, tensor.Values);
        }

        Assert.Equal(expected.TrainingLoss, last.TrainingLoss);
        Assert.Equal(expected.ValidationLoss, last.ValidationLoss);
    }

    // Criterion 5
    [Fact]
    public async Task Training_does_not_change_the_loaded_model_or_the_weights_file()
    {
        var client = _factory.CreateClient();
        var bytesBefore = await File.ReadAllBytesAsync(_factory.WeightsPath);
        var (weightsBefore, forwardBefore, generateBefore) = await Snapshot(client);
        await using var connection = Connect(_factory);

        await Collect(connection, Small(60, 20));
        await Collect(connection, Small(30, 10, seed: 3));

        var (weightsAfter, forwardAfter, generateAfter) = await Snapshot(client);
        Assert.Equal(weightsBefore, weightsAfter);
        Assert.Equal(forwardBefore, forwardAfter);
        Assert.Equal(generateBefore, generateAfter);
        Assert.Equal(bytesBefore, await File.ReadAllBytesAsync(_factory.WeightsPath));
    }

    // Criterion 6
    [Fact]
    public async Task A_second_run_while_one_is_running_fails_with_a_clear_message()
    {
        var run = new Blocking();
        using var host = _factory.WithTrainRun(run.Run);
        await using var first = Connect(host);
        await using var second = Connect(host);
        await first.StartAsync();
        var stream = first.StreamAsync<TrainingEvent>("Train", Small()).GetAsyncEnumerator();
        Assert.True(await stream.MoveNextAsync());
        Assert.Equal("started", stream.Current.Type);
        Assert.True(run.Entered.Wait(Timeout));

        var e = await Fails(second, Small());

        Assert.Contains("already in progress", e.Message);
        await first.StopAsync();
        await stream.DisposeAsync();
    }

    [Fact]
    public async Task The_slot_is_free_after_the_client_cancels_the_stream()
    {
        var run = new Blocking();
        using var host = _factory.WithTrainRun(run.Run);
        await using var connection = Connect(host);
        await connection.StartAsync();
        using var cts = new CancellationTokenSource();
        var stream = connection.StreamAsync<TrainingEvent>("Train", Small(), cts.Token).GetAsyncEnumerator(cts.Token);
        Assert.True(await stream.MoveNextAsync());
        Assert.True(run.Entered.Wait(Timeout));

        await cts.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => { while (await stream.MoveNextAsync()) { } });

        Assert.True(run.Ended.Wait(Timeout), "The run did not observe the cancelled token.");
        run.Mode = Mode.Real;
        await WaitUntilFree(connection);
    }

    [Fact]
    public async Task The_slot_is_free_after_the_client_disconnects()
    {
        var run = new Blocking();
        using var host = _factory.WithTrainRun(run.Run);
        await using var gone = Connect(host);
        await gone.StartAsync();
        var stream = gone.StreamAsync<TrainingEvent>("Train", Small()).GetAsyncEnumerator();
        Assert.True(await stream.MoveNextAsync());
        Assert.True(run.Entered.Wait(Timeout));

        await gone.StopAsync();

        Assert.True(run.Ended.Wait(Timeout), "The run did not observe the disconnect.");
        run.Mode = Mode.Real;
        await using var next = Connect(host);
        await WaitUntilFree(next);
    }

    [Fact]
    public async Task The_slot_is_free_after_a_run_completes()
    {
        await using var connection = Connect(_factory);

        await Collect(connection, Small(10, 10));
        var again = await Collect(connection, Small(10, 10));

        Assert.Equal("completed", again[^1].Type);
    }

    [Fact]
    public async Task A_cancelled_run_sends_nothing_more()
    {
        var run = new Blocking { Mode = Mode.Real };
        using var host = _factory.WithTrainRun(run.Run);
        await using var connection = Connect(host);
        await connection.StartAsync();
        using var cts = new CancellationTokenSource();
        var received = 0;

        try
        {
            await foreach (var e in connection.StreamAsync<TrainingEvent>("Train", Small(20000, 10), cts.Token))
            {
                received++;
                if (received == 3)
                {
                    await cts.CancelAsync();
                }
            }
        }
        catch (OperationCanceledException)
        {
        }

        Assert.InRange(received, 3, 3 + 5);
        await WaitUntilFree(connection);
    }

    // Criterion 7
    [Theory]
    [InlineData(0, "steps")]
    [InlineData(20001, "steps")]
    public async Task Steps_outside_the_limits_fail_naming_the_field(int steps, string field)
    {
        await using var connection = Connect(_factory);

        var e = await Fails(connection, Small(steps));

        Assert.Contains(field, e.Message);
        await WaitUntilFree(connection);
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(-0.5f)]
    [InlineData(1.5f)]
    public async Task A_learning_rate_outside_the_limits_fails_naming_the_field(float learningRate)
    {
        await using var connection = Connect(_factory);

        var e = await Fails(connection, Small() with { LearningRate = learningRate });

        Assert.Contains("learningRate", e.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(65)]
    public async Task A_batch_size_outside_the_limits_fails_naming_the_field(int batchSize)
    {
        await using var connection = Connect(_factory);

        var e = await Fails(connection, Small() with { BatchSize = batchSize });

        Assert.Contains("batchSize", e.Message);
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    public async Task An_any_start_fraction_outside_the_limits_fails_naming_the_field(double fraction)
    {
        await using var connection = Connect(_factory);

        var e = await Fails(connection, Small() with { AnyStartFraction = fraction });

        Assert.Contains("anyStartFraction", e.Message);
    }

    [Theory]
    [InlineData(9)]
    [InlineData(1001)]
    public async Task A_report_interval_outside_the_limits_fails_naming_the_field(int reportEvery)
    {
        await using var connection = Connect(_factory);

        var e = await Fails(connection, Small(reportEvery: reportEvery));

        Assert.Contains("reportEvery", e.Message);
    }

    [Fact]
    public async Task The_limits_themselves_are_accepted()
    {
        await using var connection = Connect(_factory);

        var events = await Collect(connection, new TrainRequest(-1, 1, 1f, 1, 0, 1000));

        Assert.Equal("completed", events[^1].Type);
    }

    [Fact]
    public async Task Missing_values_take_the_defaults()
    {
        var steps = 0;
        var run = new Blocking
        {
            Mode = Mode.Custom,
            Custom = (_, _, _, o, _, _) =>
            {
                steps = o.Steps;
                throw new TrainingDivergedException(1, "stop here");
            },
        };
        using var host = _factory.WithTrainRun(run.Run);
        await using var connection = Connect(host);

        await Fails(connection, new TrainRequest(null, null, null, null, null, null));

        Assert.Equal(TrainOptions.Default.Steps, steps);
    }

    [Fact]
    public async Task A_missing_corpus_says_to_run_make_corpus_and_leaves_the_slot_free()
    {
        using var host = _factory.WithWebHostBuilder(b => b.ConfigureAppConfiguration((_, c) =>
            c.AddInMemoryCollection(new Dictionary<string, string?> { ["Training:CorpusPath"] = Path.Combine(Path.GetTempPath(), "no-such-corpus.txt") })));
        await using var connection = Connect(host);

        var e = await Fails(connection, Small());

        Assert.Contains("make-corpus", e.Message);
        var again = await Fails(connection, Small());
        Assert.DoesNotContain("already in progress", again.Message);
    }

    [Fact]
    public async Task A_corpus_with_characters_outside_the_vocabulary_says_to_run_make_corpus()
    {
        var path = Path.Combine(Path.GetTempPath(), "llm-bad-corpus-" + Guid.NewGuid().ToString("N") + ".txt");
        await File.WriteAllTextAsync(path, "THE CAT 1\nsecond line.\n");
        try
        {
            using var host = _factory.WithWebHostBuilder(b => b.ConfigureAppConfiguration((_, c) =>
                c.AddInMemoryCollection(new Dictionary<string, string?> { ["Training:CorpusPath"] = path })));
            await using var connection = Connect(host);

            var e = await Fails(connection, Small());

            Assert.Contains("make-corpus", e.Message);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task A_diverged_run_fails_with_a_message_naming_the_step_and_frees_the_slot()
    {
        var run = new Blocking
        {
            Mode = Mode.Custom,
            Custom = (_, _, _, _, _, _) => throw new TrainingDivergedException(37, "Training diverged at step 37: the loss or a gradient is not a finite number."),
        };
        using var host = _factory.WithTrainRun(run.Run);
        await using var connection = Connect(host);

        var e = await Fails(connection, Small());

        Assert.Contains("step 37", e.Message);
        run.Mode = Mode.Real;
        await WaitUntilFree(connection);
    }

    [Fact]
    public async Task Any_other_failure_of_the_run_reaches_the_client_as_a_message_and_frees_the_slot()
    {
        var run = new Blocking { Mode = Mode.Custom, Custom = (_, _, _, _, _, _) => throw new InvalidOperationException("disk on fire") };
        using var host = _factory.WithTrainRun(run.Run);
        await using var connection = Connect(host);

        var e = await Fails(connection, Small());

        Assert.Contains("disk on fire", e.Message);
        run.Mode = Mode.Real;
        await WaitUntilFree(connection);
    }

    // Criterion 8
    [Fact]
    public void The_hub_only_calls_the_session_and_the_api_does_no_model_math()
    {
        var hub = File.ReadAllText(Path.Combine(FindApiDirectory(), "Hubs", "TrainingHub.cs"));

        Assert.Contains("session.Run(", hub);
        Assert.DoesNotContain("TensorOps", hub);
        Assert.DoesNotContain("MathF.", hub);
        Assert.DoesNotContain("Transformer", hub);
    }

    private static string Serialize(IEnumerable<TrainingEvent> events) => JsonSerializer.Serialize(events);

    private static async Task<(string Weights, string Forward, string Generate)> Snapshot(HttpClient client)
    {
        var weights = await client.GetStringAsync("/api/weights");
        var forward = await (await client.PostAsJsonAsync("/api/forward", new ForwardRequest("the cat ran."))).Content.ReadAsStringAsync();
        var generate = await (await client.PostAsJsonAsync("/api/generate", new GenerateRequest("the ", 0.7f, 5, 1, 10))).Content.ReadAsStringAsync();
        return (weights, forward, generate);
    }

    private static string FindApiDirectory()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "tiny", "Llm.Api", "Llm.Api.csproj");
            if (File.Exists(candidate))
            {
                return Path.GetDirectoryName(candidate)!;
            }
        }

        throw new DirectoryNotFoundException("Llm.Api not found above the test output folder.");
    }

    private enum Mode
    {
        Block,
        Real,
        Custom,
    }
}
