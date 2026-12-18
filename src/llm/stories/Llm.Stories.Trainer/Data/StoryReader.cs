using System.Text;

namespace Llm.Stories.Trainer.Data;

/// <summary>One story as it stands in the file: its exact bytes up to and including the separator
/// line, and where the story text ends.</summary>
/// <param name="Raw">Every byte of the story, line endings as in the file, including the separator line.</param>
/// <param name="BodyLength">Bytes before the separator line. The story text is <c>Raw[..BodyLength]</c>.</param>
/// <param name="HasSeparator">False only for a last story that ends the file without a separator line.</param>
public sealed record StoryBlock(byte[] Raw, int BodyLength, bool HasSeparator)
{
   public ReadOnlySpan<byte> Body => Raw.AsSpan(0, BodyLength);
}

/// <summary>Streams stories out of a file of stories separated by lines that equal
/// <c>&lt;|endoftext|&gt;</c>. Works on bytes, so output written from the blocks is byte-identical to
/// the source and a hash of it never depends on text decoding. Only one story is in memory at a
/// time. A separator line may end in <c>\r\n</c> or <c>\n</c> (or have no line ending at the very end).</summary>
public static class StoryReader
{
   public const string Separator = "<|endoftext|>";

   private static readonly byte[] SeparatorBytes = Encoding.ASCII.GetBytes(Separator);

   public static IEnumerable<StoryBlock> Read(string path)
   {
      using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.SequentialScan);
      var chunk = new byte[1 << 20];
      var story = new byte[1 << 16];
      var length = 0;
      var lineStart = 0;

      int read;
      while ((read = stream.Read(chunk, 0, chunk.Length)) > 0)
      {
         var offset = 0;
         while (offset < read)
         {
            var span = chunk.AsSpan(offset, read - offset);
            var newline = span.IndexOf((byte)'\n');
            var take = newline < 0 ? span.Length : newline + 1;

            if (length + take > story.Length)
               Array.Resize(ref story, Math.Max(story.Length * 2, length + take));
            span[..take].CopyTo(story.AsSpan(length));
            length += take;
            offset += take;

            if (newline < 0)
               continue;

            if (IsSeparatorLine(story.AsSpan(lineStart, length - lineStart)))
            {
               yield return new StoryBlock(story.AsSpan(0, length).ToArray(), lineStart, true);
               length = 0;
               lineStart = 0;
            }
            else
            {
               lineStart = length;
            }
         }
      }

      if (length > 0)
      {
         if (IsSeparatorLine(story.AsSpan(lineStart, length - lineStart)))
            yield return new StoryBlock(story.AsSpan(0, length).ToArray(), lineStart, true);
         else
            yield return new StoryBlock(story.AsSpan(0, length).ToArray(), length, false);
      }
   }

   /// <summary>The complete stories of a file as text, for tokenizer training and encoding. A story
   /// whose bytes are not valid UTF-8 is an error: its text could not be restored exactly.</summary>
   public static IEnumerable<string> ReadTexts(string path)
   {
      var strict = new UTF8Encoding(false, throwOnInvalidBytes: true);
      var index = 0;
      foreach (var block in Read(path))
      {
         if (!block.HasSeparator)
            yield break;

         index++;
         string text;
         try
         {
            text = strict.GetString(block.Body);
         }
         catch (DecoderFallbackException e)
         {
            throw new InvalidDataException($"{path}: story {index} is not valid UTF-8 ({e.Message}).", e);
         }

         yield return text;
      }
   }

   private static bool IsSeparatorLine(ReadOnlySpan<byte> line)
   {
      if (line.Length > 0 && line[^1] == (byte)'\n')
         line = line[..^1];
      if (line.Length > 0 && line[^1] == (byte)'\r')
         line = line[..^1];
      return line.SequenceEqual(SeparatorBytes);
   }
}
