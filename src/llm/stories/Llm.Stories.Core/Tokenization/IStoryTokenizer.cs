namespace Llm.Stories.Core.Tokenization;

/// <summary>Subword tokenizer of the stories model. Separate from the tiny model's character
/// tokenizer, because it needs incremental decoding and an identity hash that weight files record.</summary>
public interface IStoryTokenizer
{
   /// <summary>Number of token ids: 256 bytes, the end-of-story token and every learned merge.</summary>
   int VocabSize { get; }

   /// <summary>Id of the end-of-story token (<see cref="PieceSplitter.EndMarker"/>).</summary>
   int EndId { get; }

   /// <summary>SHA-256 (lowercase hex) over the end id and the merge list. Weight and token files
   /// record it so they can refuse a different tokenizer.</summary>
   string Identity { get; }

   int[] Encode(string text);

   /// <summary>Text of a complete id sequence. An incomplete trailing UTF-8 sequence becomes the
   /// replacement character; this never throws for bad bytes.</summary>
   string Decode(IReadOnlyList<int> ids);

   /// <summary>A decoder that can be fed one id at a time (streaming generation).</summary>
   StoryDecoder CreateDecoder();

   /// <summary>A token for display: printable text as is, control characters and bytes that are not
   /// valid UTF-8 as escapes such as <c>\n</c> or <c>\xE2</c>.</summary>
   string TokenText(int id);
}
