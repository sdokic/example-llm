using Llm.Core.Model;
using Llm.Core.Tensors;

namespace Llm.Core.Training;

/// <summary>
/// One gradient tensor per model parameter, with the same names
/// andshapes as <see cref="ParameterSpec"/>.
/// </summary>
public sealed class ModelGradients
{
   private readonly Dictionary<string, Tensor> _tensors;

   private ModelGradients(ParameterSpec spec, Dictionary<string, Tensor> tensors)
   {
      Spec = spec;
      _tensors = tensors;
   }

   public ParameterSpec Spec { get; }

   public Tensor this[string name] =>
       _tensors.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"Unknown gradient '{name}'.");

   public static ModelGradients Zeros(ParameterSpec spec)
   {
      ArgumentNullException.ThrowIfNull(spec);
      return new ModelGradients(spec, spec.Parameters.ToDictionary(p => p.Name, p => new Tensor(p.Shape)));
   }

   /// <summary>
   /// Multiplies every gradient value by <paramref name="factor"/>.</summary>
   public void Scale(float factor)
   {
      foreach (var tensor in _tensors.Values)
      {
         for (var i = 0; i < tensor.Length; i++)
         {
            tensor.Data[i] *= factor;
         }
      }
   }

   /// <summary>
   /// The L2 norm of all gradient values together.</summary>
   public double GlobalNorm()
   {
      var sum = 0.0;
      foreach (var tensor in _tensors.Values)
      {
         foreach (var v in tensor.Data)
         {
            sum += (double)v * v;
         }
      }

      return Math.Sqrt(sum);
   }

   /// <summary>
   /// Scales all gradients down when their global norm is
   /// above <paramref name="maxNorm"/>. Returns the norm before clipping.
   /// A norm that is not finite is returned unchanged and nothing
   /// is scaled, so the caller can detect it.
   /// </summary>
   public double ClipGlobalNorm(double maxNorm)
   {
      var norm = GlobalNorm();
      if (double.IsFinite(norm) && norm > maxNorm)
      {
         Scale((float)(maxNorm / norm));
      }

      return norm;
   }

   public bool AllFinite() => _tensors.Values.All(t => t.Data.All(float.IsFinite));
}
