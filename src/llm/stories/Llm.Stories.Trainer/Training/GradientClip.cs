namespace Llm.Stories.Trainer.Training;

/// <summary>Global gradient-norm clipping: when the norm of all gradients together is above
/// <c>maxNorm</c>, every gradient is scaled by <c>maxNorm / norm</c>.</summary>
public static class GradientClip
{
   /// <summary>Clips in place and returns the norm before clipping. A non-finite norm is returned
   /// as is and nothing is changed (the caller reports the divergence). <paramref name="maxNorm"/> 0
   /// turns clipping off (the norm is still returned).</summary>
   public static double Apply(StoriesGradients gradients, double maxNorm)
   {
      ArgumentNullException.ThrowIfNull(gradients);
      var norm = gradients.GlobalNorm();
      if (maxNorm > 0 && double.IsFinite(norm) && norm > maxNorm)
         gradients.Scale((float)(maxNorm / norm));
      return norm;
   }
}
