using Llm.Core.Training;
using Llm.Core.Model;

namespace Llm.Trainer.Training;

/// <summary>
/// Adam optimizer with bias correction.
/// It updates the tensors of a <see cref="ModelWeights"/> in place.
/// </summary>
public sealed class Adam
{
   private readonly float _learningRate;
   private readonly float _beta1;
   private readonly float _beta2;
   private readonly float _epsilon;
   private readonly Dictionary<string, float[]> _firstMoment = [];
   private readonly Dictionary<string, float[]> _secondMoment = [];

   public Adam(float learningRate, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f)
   {
      if (!float.IsFinite(learningRate) || learningRate <= 0)
      {
         throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "The learning rate must be a positive number.");
      }

      _learningRate = learningRate;
      _beta1 = beta1;
      _beta2 = beta2;
      _epsilon = epsilon;
   }

   /// <summary>
   /// Number of steps taken so far.
   /// </summary>
   public int Steps { get; private set; }

   public void Step(ModelWeights weights, ModelGradients gradients)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(gradients);
      Steps++;

      var correction1 = 1.0 - Math.Pow(_beta1, Steps);
      var correction2 = 1.0 - Math.Pow(_beta2, Steps);

      foreach (var parameter in weights.Spec.Parameters)
      {
         var w = weights.Get(parameter.Name).Data;
         var g = gradients[parameter.Name].Data;

         if (!_firstMoment.TryGetValue(parameter.Name, out var m))
         {
            m = new float[w.Length];
            _firstMoment[parameter.Name] = m;
            _secondMoment[parameter.Name] = new float[w.Length];
         }

         var v = _secondMoment[parameter.Name];
         for (var i = 0; i < w.Length; i++)
         {
            m[i] = (_beta1 * m[i]) + ((1f - _beta1) * g[i]);
            v[i] = (_beta2 * v[i]) + ((1f - _beta2) * g[i] * g[i]);
            var mHat = m[i] / correction1;
            var vHat = v[i] / correction2;
            w[i] -= (float)(_learningRate * mHat / (Math.Sqrt(vHat) + _epsilon));
         }
      }
   }
}
