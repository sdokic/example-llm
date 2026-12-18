using Llm.Stories.Core.Model;

namespace Llm.Stories.Trainer.Training;

/// <summary>A buffer shaped like the weights: the same contiguous layout and tensor list, so the
/// optimizer walks weights and gradients side by side.</summary>
public sealed class StoriesGradients
{
   public StoriesGradients(StoriesConfig config)
   {
      Spec = new StoriesSpec(config);
      Data = new float[Spec.Total];
   }

   public StoriesSpec Spec { get; }

   public StoriesConfig Config => Spec.Config;

   public float[] Data { get; }

   public Span<float> Get(string name)
   {
      var tensor = Spec.Find(name);
      return Data.AsSpan(tensor.Offset, tensor.Count);
   }

   public void Zero() => Array.Clear(Data);

   /// <summary>Square root of the sum of squares of every gradient value (summed in double, in order).</summary>
   public double GlobalNorm()
   {
      var sum = 0.0;
      foreach (var g in Data)
         sum += (double)g * g;
      return Math.Sqrt(sum);
   }

   public void Scale(float factor)
   {
      for (var i = 0; i < Data.Length; i++)
         Data[i] *= factor;
   }
}
