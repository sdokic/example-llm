using Llm.Stories.Core.Model;

namespace Llm.Stories.Trainer.Training;

/// <summary>Adam with bias correction and no weight decay, over the contiguous parameter array
/// (adapted from the tiny trainer's per-tensor version). The learning rate is passed to every step
/// because it follows a schedule. Moments and the step count are public state so a checkpoint can
/// save and restore them.</summary>
public sealed class StoriesAdam
{
   private readonly float _beta1;
   private readonly float _beta2;
   private readonly double _epsilon;

   public StoriesAdam(int parameterCount, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
   {
      if (parameterCount < 1)
         throw new ArgumentOutOfRangeException(nameof(parameterCount));

      _beta1 = (float)beta1;
      _beta2 = (float)beta2;
      _epsilon = epsilon;
      FirstMoment = new float[parameterCount];
      SecondMoment = new float[parameterCount];
   }

   public float[] FirstMoment { get; }

   public float[] SecondMoment { get; }

   /// <summary>Steps taken so far (also the bias-correction exponent).</summary>
   public int Steps { get; set; }

   public void Step(StoriesWeights weights, StoriesGradients gradients, double learningRate)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(gradients);
      if (weights.Data.Length != FirstMoment.Length || gradients.Data.Length != FirstMoment.Length)
         throw new ArgumentException("Weights, gradients and optimizer state must have the same size.");
      if (!(learningRate >= 0) || !double.IsFinite(learningRate))
         throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "The learning rate must be a finite number, 0 or more.");

      Steps++;
      var correction1 = 1.0 - Math.Pow(_beta1, Steps);
      var correction2 = 1.0 - Math.Pow(_beta2, Steps);

      var w = weights.Data;
      var g = gradients.Data;
      var m = FirstMoment;
      var v = SecondMoment;
      for (var i = 0; i < w.Length; i++)
      {
         m[i] = (_beta1 * m[i]) + ((1f - _beta1) * g[i]);
         v[i] = (_beta2 * v[i]) + ((1f - _beta2) * g[i] * g[i]);
         var mHat = m[i] / correction1;
         var vHat = v[i] / correction2;
         w[i] -= (float)(learningRate * mHat / (Math.Sqrt(vHat) + _epsilon));
      }
   }
}
