using Llm.Api.Contracts;
using Llm.Api.Training;
using Microsoft.AspNetCore.SignalR;

namespace Llm.Api.Hubs;

/// <summary>Streams a training run to the caller.
/// The run belongs to the call: cancelling the stream or
/// disconnecting ends it.</summary>
public sealed class TrainingHub(TrainingSession session) : Hub
{
   /// <summary>The original stream: combined progress events with losses, a sample and all tensors.</summary>
   public IAsyncEnumerable<TrainingEvent> Train(TrainRequest request, CancellationToken cancellationToken) =>
       session.Run(request, cancellationToken);

   /// <summary>The live stream (case 015): lightweight progress, throttled snapshots, replaceable intermediates. See CLAUDE.md.</summary>
   public IAsyncEnumerable<LiveTrainingEvent> TrainLive(TrainRequest request, CancellationToken cancellationToken) =>
       session.RunLive(request, cancellationToken);
}
