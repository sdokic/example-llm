using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Trainer.Training;
using Microsoft.AspNetCore.SignalR;

namespace Llm.Api.Training;

/// <summary>
/// The limits of a browser training run.
/// A bad value fails with a <see cref="HubException"/>
/// that names the field.
/// </summary>
internal static class TrainingValidation
{
   public const int DefaultReportEvery = RequestLimits.DefaultReportEvery;

   public static TrainOptions Validate(TrainRequest? request)
   {
      request ??= new TrainRequest(null, null, null, null, null, null);
      var defaults = TrainOptions.Default;
      var errors = new Dictionary<string, string[]>();

      var steps = request.Steps ?? defaults.Steps;
      if (steps is < RequestLimits.MinTrainSteps or > RequestLimits.MaxTrainSteps)
      {
         errors["steps"] = [$"steps must be a whole number from {RequestLimits.MinTrainSteps} to {RequestLimits.MaxTrainSteps}."];
      }

      var learningRate = request.LearningRate ?? defaults.LearningRate;
      if (!(learningRate > 0 && learningRate <= 1))
      {
         errors["learningRate"] = ["learningRate must be above 0 and at most 1."];
      }

      var batchSize = request.BatchSize ?? defaults.BatchSize;
      if (batchSize is < RequestLimits.MinBatchSize or > RequestLimits.MaxBatchSize)
      {
         errors["batchSize"] = [$"batchSize must be a whole number from {RequestLimits.MinBatchSize} to {RequestLimits.MaxBatchSize}."];
      }

      var anyStart = request.AnyStartFraction ?? defaults.AnyStartFraction;
      if (!(anyStart >= 0 && anyStart <= 1))
      {
         errors["anyStartFraction"] = ["anyStartFraction must be from 0 to 1."];
      }

      var reportEvery = request.ReportEvery ?? DefaultReportEvery;
      if (reportEvery is < RequestLimits.MinReportEvery or > RequestLimits.MaxReportEvery)
      {
         errors["reportEvery"] = [$"reportEvery must be a whole number from {RequestLimits.MinReportEvery} to {RequestLimits.MaxReportEvery}."];
      }

      if (errors.Count > 0)
      {
         throw ValidationEnvelope.ToException(errors);
      }

      // LogEvery is the report interval: the loop reports at step 0, every reportEvery steps and at the last step.
      return new TrainOptions(request.Seed ?? defaults.Seed, steps, learningRate, batchSize, defaults.ClipNorm, reportEvery, anyStart);
   }
}
