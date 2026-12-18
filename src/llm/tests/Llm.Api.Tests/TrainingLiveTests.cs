using System.Diagnostics;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Api.Training;
using Llm.Core.Model;
using Llm.Trainer.Training;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http.Connections;
using Microsoft.AspNetCore.SignalR;
using Microsoft.AspNetCore.SignalR.Client;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Xunit.Abstractions;

namespace Llm.Api.Tests;

/// <summary>A clock the test moves by hand, so the snapshot cadence is exact.</summary>
internal sealed class ManualTimeProvider : TimeProvider
{
    private long _ticks;

    public void Advance(TimeSpan by) => Interlocked.Add(ref _ticks, by.Ticks * Stopwatch.Frequency / TimeSpan.TicksPerSecond);

    public override long GetTimestamp() => Interlocked.Read(ref _ticks);

    public override long TimestampFrequency => Stopwatch.Frequency;
}

/// <summary>Case 015: the live stream, its mailbox, snapshot cadence, cancellation and compatibility with the original stream.</summary>
public sealed class TrainingLiveTests(ApiFactory factory, ITestOutputHelper output) : IClassFixture<ApiFactory>
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(30);

    private static TrainRequest Request(int steps, int reportEvery = 50, long? seed = null) => new(seed, steps, null, null, null, reportEvery);

    private static LiveTrainingEvent Progress(int step) => LiveTrainingEvent.ProgressOf(step, step, 1f, 1f, 1f);

    private static LiveTrainingEvent Snapshot(int step, bool final = false) =>
        LiveTrainingEvent.SnapshotOf(step, step, "the x", [new TensorDto("t", [1], [step])], final);

    private static LiveTrainingEvent Started() =>
        new(LiveTrainingEvent.Started, null, 0, 10, 1, 1, 1, 1f, 50, 250, 1, null, null, null, null, null, null);

    private TrainingSession NewSession(TrainRun? run = null, TimeProvider? time = null) =>
        new(factory.Services.GetRequiredService<ModelService>(), factory.Services.GetRequiredService<IConfiguration>(),
            factory.Services.GetRequiredService<IHostEnvironment>(), run, time);

    private static async Task<List<T>> ReadAll<T>(IAsyncEnumerable<T> stream)
    {
        using var cts = new CancellationTokenSource(Timeout);
        var items = new List<T>();
        await foreach (var item in stream.WithCancellation(cts.Token))
        {
            items.Add(item);
        }

        return items;
    }

    /// <summary>A fake trainer: reports at the given steps with real weights, advancing the clock before each report.</summary>
    private static TrainRun Fake(ManualTimeProvider? time, TimeSpan perReport, int[] steps, Action<ModelWeights>? afterReports = null) =>
        (config, _, _, options, progress, token) =>
        {
            var weights = ModelWeights.CreateRandom(config, 1);
            foreach (var step in steps)
            {
                token.ThrowIfCancellationRequested();
                time?.Advance(perReport);
                progress?.Invoke(new TrainProgress(step, 2f, 2f, 2.5f, weights));
            }

            afterReports?.Invoke(weights);
            return new TrainResult(weights, 1.5f, 1.75f);
        };

    // ---- mailbox ----

    [Fact]
    public async Task The_mailbox_keeps_only_the_newest_pending_progress_and_snapshot_and_delivers_started_first()
    {
        var mailbox = new LiveMailbox();
        mailbox.PublishProgress(Progress(0));
        mailbox.PublishStarted(Started());
        for (var i = 1; i <= 10_000; i++)
        {
            mailbox.PublishProgress(Progress(i));
            mailbox.PublishSnapshot(Snapshot(i));
        }

        await using var reader = mailbox.ReadAllAsync(CancellationToken.None).GetAsyncEnumerator();
        var events = new List<LiveTrainingEvent>();
        for (var i = 0; i < 3; i++)
        {
            Assert.True(await reader.MoveNextAsync());
            events.Add(reader.Current);
        }

        // Nothing else was stored: after the three, the reader waits until the stream is closed.
        var next = reader.MoveNextAsync().AsTask();
        Assert.False(next.IsCompleted);
        mailbox.Close();
        Assert.False(await next.WaitAsync(Timeout));

        Assert.Equal(["started", "snapshot", "progress"], events.Select(e => e.Type));
        Assert.Equal(10_000, events[1].Step);
        Assert.Equal(10_000, events[2].Step);
    }

    [Fact]
    public async Task The_mailbox_drops_pending_intermediates_at_success_and_delivers_the_final_snapshot_before_completed()
    {
        var mailbox = new LiveMailbox();
        mailbox.PublishStarted(Started());
        mailbox.PublishProgress(Progress(50));
        mailbox.PublishSnapshot(Snapshot(50));
        mailbox.Complete(Snapshot(100, final: true), LiveTrainingEvent.CompletedOf(100, 100, 1f, 1f));

        var events = await ReadAll(mailbox.ReadAllAsync(CancellationToken.None));

        Assert.Equal(["started", "snapshot", "completed"], events.Select(e => e.Type));
        Assert.True(events[1].Final);
        Assert.Equal(100, events[1].Step);
    }

    [Fact]
    public async Task The_mailbox_delivers_started_then_throws_the_failure_and_never_completes()
    {
        var mailbox = new LiveMailbox();
        mailbox.PublishStarted(Started());
        mailbox.PublishProgress(Progress(50));
        mailbox.Fail(new HubException("Training diverged at step 37."));

        await using var e = mailbox.ReadAllAsync(CancellationToken.None).GetAsyncEnumerator();
        Assert.True(await e.MoveNextAsync());
        Assert.Equal("started", e.Current.Type);
        var error = await Assert.ThrowsAsync<HubException>(async () => await e.MoveNextAsync());
        Assert.Contains("step 37", error.Message);
    }

    [Fact]
    public async Task A_pending_read_wakes_up_for_a_publish_and_stops_when_cancelled()
    {
        var mailbox = new LiveMailbox();
        using var cts = new CancellationTokenSource();
        await using var e = mailbox.ReadAllAsync(cts.Token).GetAsyncEnumerator();

        var first = e.MoveNextAsync().AsTask();
        Assert.False(first.IsCompleted);
        mailbox.PublishProgress(Progress(5));
        Assert.True(await first.WaitAsync(Timeout));
        Assert.Equal(5, e.Current.Step);

        var second = e.MoveNextAsync().AsTask();
        await cts.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => second.WaitAsync(Timeout));
    }

    // ---- cadence ----

    [Fact]
    public async Task Progress_has_no_weights_or_sample_and_snapshots_follow_the_step_and_time_policy()
    {
        // Reports every 100 steps, 400 ms apart: eligible when 250 steps and 1 s have passed since the last snapshot.
        // Snapshots: 0, then 300 (3 reports), then 600, then 900; step 1000 is the final report and comes from the result.
        var time = new ManualTimeProvider();
        var steps = Enumerable.Range(0, 11).Select(i => i * 100).ToArray();
        var session = NewSession(Fake(time, TimeSpan.FromMilliseconds(400), steps), time);

        var events = await ReadAll(session.RunLive(Request(1000, 50), CancellationToken.None));

        Assert.Equal("started", events[0].Type);
        Assert.Equal(50, events[0].ReportEvery);
        Assert.Equal(TrainingSession.SnapshotMinSteps, events[0].SnapshotMinSteps);
        Assert.Equal(TrainingSession.SnapshotMinSeconds, events[0].SnapshotMinSeconds);
        Assert.All(events.Where(e => e.Type == "progress"), e =>
        {
            Assert.Null(e.Tensors);
            Assert.Null(e.Sample);
            Assert.NotNull(e.TrainingLoss);
            Assert.NotNull(e.ElapsedMs);
        });
        Assert.Equal(["snapshot", "completed"], events.TakeLast(2).Select(e => e.Type));
        Assert.True(events[^2].Final);
        Assert.Equal(1000, events[^2].Step);
        Assert.Equal(1.5f, events[^1].TrainingLoss);
        Assert.Equal(1.75f, events[^1].ValidationLoss);
        // Four intermediate captures (0, 300, 600, 900) plus exactly one final capture.
        Assert.Equal(5, session.SnapshotsBuilt);
        Assert.All(events.Where(e => e.Type == "snapshot" && e.Final != true), e => Assert.Contains(e.Step, new int?[] { 0, 300, 600, 900 }));
    }

    [Fact]
    public async Task A_slow_consumer_does_not_block_the_worker_and_still_gets_the_final_snapshot_and_completed()
    {
        var published = new ManualResetEventSlim();
        var steps = Enumerable.Range(0, 5000).ToArray();
        var session = NewSession(Fake(null, TimeSpan.Zero, steps, _ => published.Set()));

        await using var e = session.RunLive(Request(5000, 10), CancellationToken.None).GetAsyncEnumerator();
        Assert.True(await e.MoveNextAsync());
        Assert.Equal("started", e.Current.Type);

        // The consumer reads nothing now; the worker must still finish all 5000 reports.
        Assert.True(published.Wait(Timeout), "the worker was blocked by a consumer that does not read");

        var rest = new List<LiveTrainingEvent>();
        while (await e.MoveNextAsync())
        {
            rest.Add(e.Current);
        }

        Assert.Equal(["snapshot", "completed"], rest.TakeLast(2).Select(x => x.Type));
        Assert.True(rest.Count <= 4, "at most one pending snapshot and progress besides the final results");
        Assert.True(rest[^2].Final);
    }

    [Fact]
    public async Task A_snapshot_is_a_copy_of_the_weights_at_its_step_even_if_the_weights_change_afterwards()
    {
        float[][]? original = null;
        var release = new SemaphoreSlim(0);
        var run = new TrainRun((config, _, _, _, progress, _) =>
        {
            var weights = ModelWeights.CreateRandom(config, 3);
            progress!(new TrainProgress(0, 2f, 2f, 2f, weights));
            original = weights.Spec.Parameters.Select(p => (float[])weights.Get(p.Name).Data.Clone()).ToArray();
            foreach (var p in weights.Spec.Parameters)
            {
                Array.Fill(weights.Get(p.Name).Data, 0f);
            }

            release.Wait(Timeout);
            return new TrainResult(weights, 1f, 1f);
        });
        var session = NewSession(run);

        await using var e = session.RunLive(Request(100, 50), CancellationToken.None).GetAsyncEnumerator();
        var seen = new List<LiveTrainingEvent>();
        while (!seen.Any(x => x.Type == "snapshot") && await e.MoveNextAsync())
        {
            seen.Add(e.Current);
        }

        var snapshot = seen.Single(x => x.Type == "snapshot");
        Assert.Equal(0, snapshot.Step);
        Assert.Equal(original!, snapshot.Tensors!.Select(t => t.Values).ToArray());
        Assert.Equal(TrainingSession.SamplePrompt.Length + TrainingSession.SampleLength, snapshot.Sample!.Length);
        release.Release();
        while (await e.MoveNextAsync())
        {
        }
    }

    // ---- lifecycle ----

    [Fact]
    public async Task A_failure_is_a_hub_exception_after_started_without_a_completed_event_and_frees_the_slot()
    {
        var calls = 0;
        var session = NewSession(Fake(null, TimeSpan.Zero, [0], _ =>
        {
            if (calls++ == 0) throw new TrainingDivergedException(37, "Training diverged at step 37: the loss or a gradient is not a finite number.");
        }));
        var seen = new List<string>();

        var error = await Assert.ThrowsAsync<HubException>(async () =>
        {
            await foreach (var e in session.RunLive(Request(100), CancellationToken.None))
            {
                seen.Add(e.Type);
            }
        });

        Assert.Contains("step 37", error.Message);
        Assert.DoesNotContain("completed", seen);
        Assert.Equal("started", seen[0]);
        // The slot was released: a new run starts.
        Assert.NotEmpty(await ReadAll(session.RunLive(Request(10, 10), CancellationToken.None)));
    }

    [Fact]
    public async Task Validation_and_busy_errors_use_the_same_rules_as_the_original_stream()
    {
        var entered = new ManualResetEventSlim();
        var run = new TrainRun((_, _, _, _, _, token) =>
        {
            entered.Set();
            token.WaitHandle.WaitOne();
            token.ThrowIfCancellationRequested();
            return null!;
        });
        var session = NewSession(run);

        var invalid = await Assert.ThrowsAsync<HubException>(async () => await ReadAll(session.RunLive(Request(0), CancellationToken.None)));
        Assert.Contains("steps", invalid.Message);

        using var cts = new CancellationTokenSource();
        var running = ReadAll(session.RunLive(Request(100), cts.Token));
        Assert.True(entered.Wait(Timeout));

        // One slot for both methods.
        var busyLive = await Assert.ThrowsAsync<HubException>(async () => await ReadAll(session.RunLive(Request(100), CancellationToken.None)));
        var busyLegacy = await Assert.ThrowsAsync<HubException>(async () => await ReadAll(session.Run(Request(100), CancellationToken.None)));
        Assert.Equal(TrainingSession.BusyMessage, busyLive.Message);
        Assert.Equal(TrainingSession.BusyMessage, busyLegacy.Message);

        await cts.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => running);
    }

    [Fact]
    public async Task Cancelling_stops_the_run_releases_the_slot_and_a_later_run_gets_only_its_own_events()
    {
        var entered = new ManualResetEventSlim();
        var calls = 0;
        var run = new TrainRun((config, _, _, _, progress, token) =>
        {
            if (Interlocked.Increment(ref calls) == 1)
            {
                progress!(new TrainProgress(0, 9f, 9f, 9f, ModelWeights.CreateRandom(config, 1)));
                entered.Set();
                token.WaitHandle.WaitOne();
                token.ThrowIfCancellationRequested();
            }

            progress!(new TrainProgress(50, 1f, 1f, 1f, ModelWeights.CreateRandom(config, 2)));
            return new TrainResult(ModelWeights.CreateRandom(config, 2), 1f, 1f);
        });
        var session = NewSession(run);

        using var cts = new CancellationTokenSource();
        var first = ReadAll(session.RunLive(Request(50), cts.Token));
        Assert.True(entered.Wait(Timeout));
        await cts.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => first);

        var second = await ReadAll(session.RunLive(Request(50), CancellationToken.None));

        Assert.Equal("completed", second[^1].Type);
        Assert.DoesNotContain(second, e => e.BatchLoss == 9f);
    }

    // ---- determinism and compatibility ----

    [Fact]
    public async Task Final_weights_and_losses_do_not_depend_on_the_reporting_path_or_the_consumer_speed()
    {
        var request = Request(120, 20, seed: 11);

        var legacy = await ReadAll(NewSession().Run(request, CancellationToken.None));
        var live = await ReadAll(NewSession().RunLive(request, CancellationToken.None));
        var delayed = new List<LiveTrainingEvent>();
        await foreach (var e in NewSession().RunLive(request, CancellationToken.None))
        {
            delayed.Add(e);
            await Task.Delay(5);
        }

        var last = legacy.Last(e => e.Type == "progress");
        foreach (var run in new[] { live, delayed })
        {
            var final = run.Single(e => e.Final == true);
            Assert.Equal(last.Tensors!.Select(t => t.Values), final.Tensors!.Select(t => t.Values));
            Assert.Equal(last.Sample, final.Sample);
            var completed = run[^1];
            Assert.Equal("completed", completed.Type);
            Assert.Equal(last.TrainingLoss, completed.TrainingLoss);
            Assert.Equal(last.ValidationLoss, completed.ValidationLoss);
        }
    }

    [Fact]
    public async Task The_original_Train_method_keeps_its_event_shape_and_TrainLive_works_over_the_hub()
    {
        var host = factory.WithWebHostBuilder(_ => { });
        await using var connection = new HubConnectionBuilder()
            .WithUrl(new Uri(host.Server.BaseAddress, "/hubs/training"), o =>
            {
                o.HttpMessageHandlerFactory = _ => host.Server.CreateHandler();
                o.Transports = HttpTransportType.LongPolling;
            })
            .Build();
        await connection.StartAsync();

        var legacy = new List<TrainingEvent>();
        await foreach (var e in connection.StreamAsync<TrainingEvent>("Train", Request(40, 20)))
        {
            legacy.Add(e);
        }

        var live = new List<JsonElement>();
        await foreach (var e in connection.StreamAsync<JsonElement>("TrainLive", Request(40, 20)))
        {
            live.Add(e);
        }

        Assert.Equal(["started", "progress", "progress", "progress", "completed"], legacy.Select(e => e.Type));
        Assert.All(legacy.Where(e => e.Type == "progress"), e => Assert.NotNull(e.Tensors));

        var types = live.Select(e => e.GetProperty("type").GetString()).ToList();
        Assert.Equal("started", types[0]);
        Assert.Equal(["snapshot", "completed"], types.TakeLast(2));
        Assert.True(live[^2].GetProperty("final").GetBoolean());
        Assert.Equal(16, live[^2].GetProperty("tensors").GetArrayLength());
        Assert.Equal(JsonValueKind.Number, live[0].GetProperty("snapshotMinSteps").ValueKind);
        Assert.Equal(40, live[^1].GetProperty("step").GetInt32());
    }

    // ---- measurement ----

    /// <summary>
    /// Records what the two paths cost for the same run: events, serialized bytes, snapshots built and elapsed time, with a
    /// normal and a delayed consumer. Timings are printed as evidence and never asserted.
    /// </summary>
    [Fact]
    public async Task Measurement_live_reporting_sends_fewer_and_smaller_events_than_the_original_stream()
    {
        const int steps = 400;
        var request = Request(steps, 50, seed: 42);
        var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
        long legacyBytes = 0, liveBytes = 0;
        int legacyCount = 0, liveCount = 0, livePending = 0;

        foreach (var delay in new[] { 0, 10 })
        {
            for (var round = 1; round <= 2; round++)
            {
                var watch = Stopwatch.StartNew();
                (legacyCount, legacyBytes) = (0, 0);
                await foreach (var e in NewSession().Run(request, CancellationToken.None))
                {
                    legacyCount++;
                    legacyBytes += JsonSerializer.SerializeToUtf8Bytes(e, json).Length;
                    if (delay > 0) await Task.Delay(delay);
                }

                var legacyMs = watch.ElapsedMilliseconds;

                var session = NewSession();
                var built = session.SnapshotsBuilt;
                watch.Restart();
                (liveCount, liveBytes, livePending) = (0, 0, 0);
                await foreach (var e in session.RunLive(request, CancellationToken.None))
                {
                    liveCount++;
                    if (e.Type == "snapshot") livePending++;
                    liveBytes += JsonSerializer.SerializeToUtf8Bytes(e, json).Length;
                    if (delay > 0) await Task.Delay(delay);
                }

                var liveMs = watch.ElapsedMilliseconds;
                output.WriteLine(
                    $"consumer delay {delay} ms, round {round}: original {legacyCount} events, {legacyBytes} bytes, {legacyCount - 2} snapshots built, {legacyMs} ms | " +
                    $"live {liveCount} events ({livePending} snapshots delivered), {liveBytes} bytes, {session.SnapshotsBuilt - built} snapshots built, {liveMs} ms");
            }

            Assert.True(liveBytes < legacyBytes);
            Assert.True(livePending < legacyCount - 2, "snapshots must be rarer than the original reports");
        }
    }
}
