namespace Llm.Core.Tensors;

/// <summary>A dense float tensor: a shape plus flat row-major data. Operations in <see cref="TensorOps"/>
/// never modify their inputs.</summary>
public sealed class Tensor
{
   public Tensor(int[] shape, float[]? data = null)
   {
      ArgumentNullException.ThrowIfNull(shape);
      if (shape.Length == 0 || shape.Any(d => d <= 0))
      {
         throw new ArgumentException("Shape must have at least one dimension and every dimension must be positive.", nameof(shape));
      }

      var length = 1;
      foreach (var d in shape)
      {
         length *= d;
      }

      if (data is not null && data.Length != length)
      {
         throw new ArgumentException($"Shape [{string.Join(", ", shape)}] needs {length} values but got {data.Length}.", nameof(data));
      }

      Shape = (int[])shape.Clone();
      Data = data ?? new float[length];
   }

   public int[] Shape { get; }

   public float[] Data { get; }

   public int Length => Data.Length;

   public int Rank => Shape.Length;

   /// <summary>Rows of a 2D tensor.</summary>
   public int Rows => Rank == 2 ? Shape[0] : throw new InvalidOperationException("Rows needs a 2D tensor.");

   /// <summary>Columns of a 2D tensor.</summary>
   public int Cols => Rank == 2 ? Shape[1] : throw new InvalidOperationException("Cols needs a 2D tensor.");

   public float this[int row, int col]
   {
      get => Data[(row * Cols) + col];
      set => Data[(row * Cols) + col] = value;
   }

   public Span<float> Row(int row) => Data.AsSpan(row * Cols, Cols);

   public Tensor Clone() => new(Shape, (float[])Data.Clone());

   public bool SameShape(Tensor other) => Shape.AsSpan().SequenceEqual(other.Shape);
}
