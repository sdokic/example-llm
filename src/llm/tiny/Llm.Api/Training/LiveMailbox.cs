using Llm.Api.Contracts;

namespace Llm.Api.Training;

/// <summary>
/// Hands <c>TrainLive</c> events from the training worker to the stream reader with fixed storage. At most one intermediate
/// progress and one intermediate snapshot wait at a time: a newer one replaces the older, and publishing never waits for the
/// reader. The started event, the final snapshot and the completed event are kept separately, so replacing intermediates
/// cannot lose them. Order: started, then intermediates (snapshot before progress), and on success the final snapshot and
/// completed (pending intermediates are dropped). After a failure the pending intermediates are dropped and the error is thrown.
/// </summary>
public sealed class LiveMailbox
{
    private readonly object _lock = new();
    private LiveTrainingEvent? _started;
    private LiveTrainingEvent? _progress;
    private LiveTrainingEvent? _snapshot;
    private LiveTrainingEvent? _finalSnapshot;
    private LiveTrainingEvent? _completed;
    private Exception? _error;
    private bool _closed;
    private TaskCompletionSource? _signal;

    public void PublishStarted(LiveTrainingEvent e) => Update(() => _started = e);

    public void PublishProgress(LiveTrainingEvent e) => Update(() => _progress = e);

    public void PublishSnapshot(LiveTrainingEvent e) => Update(() => _snapshot = e);

    /// <summary>Success: the final snapshot and completed event replace everything that is still pending.</summary>
    public void Complete(LiveTrainingEvent finalSnapshot, LiveTrainingEvent completed) => Update(() =>
    {
        _finalSnapshot = finalSnapshot;
        _completed = completed;
    });

    /// <summary>Failure: the error is thrown to the reader after the started event, if it was not yet delivered.</summary>
    public void Fail(Exception error) => Update(() => _error = error);

    /// <summary>Ends the stream without a completed event (cancellation).</summary>
    public void Close() => Update(() => _closed = true);

    private void Update(Action change)
    {
        TaskCompletionSource? signal;
        lock (_lock)
        {
            change();
            signal = _signal;
            _signal = null;
        }

        signal?.TrySetResult();
    }

    public async IAsyncEnumerable<LiveTrainingEvent> ReadAllAsync([System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken)
    {
        while (true)
        {
            LiveTrainingEvent? next = null;
            Task? wait = null;
            Exception? error = null;
            var done = false;
            lock (_lock)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_started is not null)
                {
                    (next, _started) = (_started, null);
                }
                else if (_error is not null)
                {
                    (_progress, _snapshot) = (null, null);
                    error = _error;
                }
                else if (_completed is not null)
                {
                    (_progress, _snapshot) = (null, null);
                    if (_finalSnapshot is not null)
                    {
                        (next, _finalSnapshot) = (_finalSnapshot, null);
                    }
                    else
                    {
                        (next, _completed) = (_completed, null);
                        done = true;
                    }
                }
                else if (_closed)
                {
                    done = true;
                }
                else if (_snapshot is not null)
                {
                    (next, _snapshot) = (_snapshot, null);
                }
                else if (_progress is not null)
                {
                    (next, _progress) = (_progress, null);
                }
                else
                {
                    _signal ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                    wait = _signal.Task;
                }
            }

            if (error is not null)
            {
                throw error;
            }

            if (next is not null)
            {
                yield return next;
            }

            if (done)
            {
                yield break;
            }

            if (wait is not null)
            {
                await wait.WaitAsync(cancellationToken);
            }
        }
    }
}
