using Llm.Core.Training;
using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;
using Llm.Trainer.Corpus;

namespace Llm.Trainer.Training;

public static class TrainingLoop
{
   /// <summary>
   /// The loss of a model that guesses every character with
   /// the same probability: ln of the vocabulary size.
   /// </summary>
   public static float UniformLoss(ModelConfig config)
   {
      ArgumentNullException.ThrowIfNull(config);
      return (float)Math.Log(config.VocabSize);
   }

   /// <summary>
   /// Trains from seeded random initialization. The same options and
   /// corpus always give the same weights on the same platform.
   /// <paramref name="progress"/> is called at step 0
   /// (the random starting weights), every
   /// <see cref="TrainOptions.LogEvery"/>
   /// steps and at the last step, never twice for one step.
   /// <paramref name="cancellationToken"/> is checked at the
   /// start of every
   /// step and throws <see cref="OperationCanceledException"/>.
   /// Nothing is written anywhere, so a cancelled run leaves nothing
   /// behind.
   /// </summary>
   public static TrainResult Train(ModelConfig config, CorpusData training, CorpusData validation, TrainOptions options, Action<TrainProgress>? progress = null, CancellationToken cancellationToken = default)
   {
      CheckModelConfig(config, training, validation, options);

      var windowLength = config.ContextLength + 1;
      var trainingWindows = training.Windows(windowLength);
      var validationWindows = validation.Windows(windowLength);

      PrintWindows(trainingWindows, validationWindows);

      var weights = ModelWeights.CreateRandom(config, options.Seed);
      var rng = new DeterministicRandom(options.Seed ^ 0x5DEECE66DL);
      var adam = new Adam(options.LearningRate);
      var batch = new int[options.BatchSize][];

      if (progress is not null)
      {
         cancellationToken.ThrowIfCancellationRequested();
         var (startTraining, startValidation) = Losses(weights, trainingWindows, validationWindows, 0);
         progress(new TrainProgress(0, startTraining, startTraining, startValidation, weights));
      }

      RunTrainingSteps(training, options, progress, windowLength, trainingWindows, validationWindows, weights, rng, adam, batch, cancellationToken);

      var finalTrainingLoss = (float)Backward.Loss(weights, trainingWindows);
      var finalValidationLoss = (float)Backward.Loss(weights, validationWindows);

      return new TrainResult(weights, finalTrainingLoss, finalValidationLoss);
   }

   private static void CheckModelConfig(ModelConfig config, CorpusData training, CorpusData validation, TrainOptions options)
   {
      ArgumentNullException.ThrowIfNull(config);
      ArgumentNullException.ThrowIfNull(training);
      ArgumentNullException.ThrowIfNull(validation);
      ArgumentNullException.ThrowIfNull(options);
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.Steps);
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.BatchSize);
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.LogEvery);
   }

   // RunTrainingSteps
   // 1. Checks cancellation and stops if requested.
   // 2. Samples a batch of text windows from the training corpus.
   // 3. Calculates loss and gradients—how wrong the predictions are and how each weight affects that error.
   // 4. Checks for divergence, throwing if the loss or gradients contain infinity or NaN.
   // 5. Clips gradients to limit excessively large updates.
   // 6. Updates the weights using the Adam optimizer.
   // 7. Reports progress every LogEvery steps and on the final step, including training and validation loss.
   // It returns void because it modifies the supplied weights object in place. Validation data measures performance; it doesn’t contribute to weight updates.

   /// <summary>
   /// Performs the training loop for the specified number of steps,
   /// updating the model weights using the Adam optimizer.
   /// </summary>
   /// <param name="training"></param>
   /// <param name="options"></param>
   /// <param name="progress"></param>
   /// <param name="windowLength"></param>
   /// <param name="trainingWindows"></param>
   /// <param name="validationWindows"></param>
   /// <param name="weights"></param>
   /// <param name="rng"></param>
   /// <param name="adam"></param>
   /// <param name="batch"></param>
   /// <param name="cancellationToken"></param>
   /// <exception cref="TrainingDivergedException"></exception>
   private static void RunTrainingSteps(CorpusData training, TrainOptions options, Action<TrainProgress>? progress, int windowLength, IReadOnlyList<int[]> trainingWindows, IReadOnlyList<int[]> validationWindows, ModelWeights weights, DeterministicRandom rng, Adam adam, int[][] batch, CancellationToken cancellationToken)
   {
      for (var step = 1; step <= options.Steps; step++)
      {
         cancellationToken.ThrowIfCancellationRequested();

         for (var i = 0; i < batch.Length; i++)
            batch[i] = training.SampleWindow(rng, windowLength, options.AnyStartFraction);

         var (loss, gradients) = Backward.LossAndGradients(weights, batch);

         if (!float.IsFinite(loss) || !gradients.AllFinite())
            throw new TrainingDivergedException(step, $"Training diverged at step {step}: the loss or a gradient is not a finite number.");

         gradients.ClipGlobalNorm(options.ClipNorm);
         adam.Step(weights, gradients);

         if (step % options.LogEvery == 0 || step == options.Steps)
         {
            var (trainingLoss, validationLoss) = Losses(weights, trainingWindows, validationWindows, step);
            progress?.Invoke(new TrainProgress(step, loss, trainingLoss, validationLoss, weights));
         }
      }
   }


   /// <summary>
   /// Debugging aid: prints the training and validation windows as decoded text.
   /// </summary>
   /// <param name="trainingWindows"></param>
   /// <param name="validationWindows"></param>
   private static void PrintWindows(IReadOnlyList<int[]> trainingWindows, IReadOnlyList<int[]> validationWindows)
   {
      var tokenizer = new CharTokenizer();
      Console.WriteLine("Training Windows: *********************");
      foreach (var window in trainingWindows)
         Console.WriteLine(tokenizer.Decode(window));

      Console.WriteLine("\nValidation Windows: *********************");
      foreach (var window in validationWindows)
         Console.WriteLine(tokenizer.Decode(window));
   }

   /*Losses ****************************************************************
   Evaluates how well the current model predicts text on two datasets:
   - Training loss: error on the text used to train the model.
   - Validation loss: error on separate text, indicating how well the model generalizes.

   It calls Backward.Loss for each dataset, checks that both results are
   finite (neither NaN nor infinity), then returns them as a tuple.

   If either result is invalid, it throws TrainingDivergedException.
   The step parameter identifies when that happened.

   This method only measures performance; it doesn’t update the
   model’s weights. Lower loss means better predictions.
   *************************************************************************/
   private static (float Training, float Validation) Losses(ModelWeights weights, IReadOnlyList<int[]> trainingWindows, IReadOnlyList<int[]> validationWindows, int step)
   {
      var trainingLoss = (float)Backward.Loss(weights, trainingWindows);
      var validationLoss = (float)Backward.Loss(weights, validationWindows);

      if (!float.IsFinite(trainingLoss) || !float.IsFinite(validationLoss))
         throw new TrainingDivergedException(step, $"Training diverged at step {step}: the loss is not a finite number.");

      return (trainingLoss, validationLoss);
   }
}
