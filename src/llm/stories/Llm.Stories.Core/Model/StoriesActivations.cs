namespace Llm.Stories.Core.Model;

/// <summary>Everything the backward pass reads from a forward pass over a batch of windows, in one
/// reusable object so training allocates nothing per step. Sized for at most
/// <see cref="MaxBatch"/> windows of <see cref="MaxPositions"/> tokens; a forward pass may use fewer.
/// The backward pass only reads these buffers.</summary>
public sealed class StoriesActivations
{
   public sealed class BlockBuffers
   {
      internal BlockBuffers(int rows, int d, int ff, int attentionCells)
      {
         Ln1Out = new float[rows * d];
         Ln1Mean = new float[rows];
         Ln1InvStd = new float[rows];
         Q = new float[rows * d];
         K = new float[rows * d];
         V = new float[rows * d];
         Attention = new float[attentionCells];
         Context = new float[rows * d];
         Mid = new float[rows * d];
         Ln2Out = new float[rows * d];
         Ln2Mean = new float[rows];
         Ln2InvStd = new float[rows];
         FfPre = new float[rows * ff];
         FfAct = new float[rows * ff];
      }

      /// <summary>Output of the first LayerNorm, [rows, d].</summary>
      public float[] Ln1Out { get; }

      public float[] Ln1Mean { get; }

      public float[] Ln1InvStd { get; }

      /// <summary>Queries, keys and values, [rows, d]; head <c>h</c> uses columns <c>h*headSize</c> onward.</summary>
      public float[] Q { get; }

      public float[] K { get; }

      public float[] V { get; }

      /// <summary>Attention weights, <c>[(window x head), T, T]</c>: row <c>i</c> of a block holds the
      /// weights of position <c>i</c> over positions <c>0..T-1</c>, exactly 0 above the diagonal.</summary>
      public float[] Attention { get; }

      /// <summary>Concatenated head outputs before the output projection, [rows, d].</summary>
      public float[] Context { get; }

      /// <summary>Residual stream after attention (input of the feed-forward sub-layer), [rows, d].</summary>
      public float[] Mid { get; }

      public float[] Ln2Out { get; }

      public float[] Ln2Mean { get; }

      public float[] Ln2InvStd { get; }

      /// <summary>Feed-forward pre-activation and activation (GELU), [rows, feedForward].</summary>
      public float[] FfPre { get; }

      public float[] FfAct { get; }
   }

   public StoriesActivations(StoriesConfig config, int maxBatch, int maxPositions)
   {
      ArgumentNullException.ThrowIfNull(config);
      config.Validate();
      if (maxBatch < 1)
         throw new ArgumentOutOfRangeException(nameof(maxBatch), maxBatch, "At least one window.");
      if (maxPositions < 1 || maxPositions > config.Context)
         throw new ArgumentOutOfRangeException(nameof(maxPositions), maxPositions, $"Positions must be 1 to the context length ({config.Context}).");

      Config = config;
      MaxBatch = maxBatch;
      MaxPositions = maxPositions;

      var rows = maxBatch * maxPositions;
      var d = config.DModel;
      Tokens = new int[rows];

      Residual = new float[config.Blocks + 1][];
      for (var i = 0; i < Residual.Length; i++)
         Residual[i] = new float[rows * d];

      var attentionCells = maxBatch * config.Heads * maxPositions * maxPositions;
      Blocks = new BlockBuffers[config.Blocks];
      for (var i = 0; i < Blocks.Length; i++)
         Blocks[i] = new BlockBuffers(rows, d, config.FeedForward, attentionCells);

      LnfOut = new float[rows * d];
      LnfMean = new float[rows];
      LnfInvStd = new float[rows];
      LastRows = new float[maxBatch * d];
      Logits = new float[rows * config.Vocab];
   }

   public StoriesConfig Config { get; }

   public int MaxBatch { get; }

   public int MaxPositions { get; }

   /// <summary>The tokens of the last forward pass, window after window.</summary>
   public int[] Tokens { get; }

   /// <summary>Windows in the last forward pass.</summary>
   public int Batch { get; internal set; }

   /// <summary>Positions per window in the last forward pass.</summary>
   public int Positions { get; internal set; }

   /// <summary>True when the last forward pass computed the output layer only for the last position
   /// of each window; such a pass cannot be differentiated.</summary>
   public bool LastOnly { get; internal set; }

   public int Rows => Batch * Positions;

   /// <summary>Rows of <see cref="Logits"/> that the last forward pass filled.</summary>
   public int LogitRows => LastOnly ? Batch : Rows;

   /// <summary>Residual stream: entry <c>b</c> is the input of block <c>b</c>, the last entry is the
   /// input of the final LayerNorm. [rows, d] each.</summary>
   public float[][] Residual { get; }

   public BlockBuffers[] Blocks { get; }

   public float[] LnfOut { get; }

   public float[] LnfMean { get; }

   public float[] LnfInvStd { get; }

   /// <summary>Final-LayerNorm rows of the last position of each window (only for last-only passes).</summary>
   public float[] LastRows { get; }

   /// <summary>Output of the tied output layer, [LogitRows, vocabulary].</summary>
   public float[] Logits { get; }

   /// <summary>Size of all buffers in bytes.</summary>
   public long Bytes => EstimateBytes(Config, MaxBatch, MaxPositions);

   /// <summary>Bytes the buffers of a (config, batch, positions) need, without allocating them.</summary>
   public static long EstimateBytes(StoriesConfig config, int maxBatch, int maxPositions)
   {
      long rows = (long)maxBatch * maxPositions;
      long d = config.DModel;
      long perBlock =
         (rows * d * 7)                                                    // ln1 out, q, k, v, context, mid, ln2 out
         + (rows * 4)                                                      // two LayerNorms: mean and inverse std
         + ((long)maxBatch * config.Heads * maxPositions * maxPositions)   // attention weights
         + (rows * config.FeedForward * 2);                                // pre-activation and activation
      long floats =
         (perBlock * config.Blocks)
         + (rows * d * (config.Blocks + 1))   // residual stream
         + (rows * d) + (rows * 2)            // final LayerNorm
         + ((long)maxBatch * d)               // last rows
         + (rows * config.Vocab);             // logits
      return (floats + rows) * 4;             // plus the int tokens
   }
}
