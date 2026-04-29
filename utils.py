import torch
import torch.nn.functional as F

# ----------------------------------------
# Beam Search Caption Generator
# ----------------------------------------
def generate_caption_beam(
    model,
    clip_feat,
    word2idx,
    idx2word,
    beam_size=7,
    max_len=30,
    length_penalty=0.6
):

    model.eval()
    device = clip_feat.device

    SOS_ID = word2idx["<s>"]
    EOS_ID = word2idx["</s>"]

    # Each beam: (sequence, score)
    sequences = [([SOS_ID], 0.0)]

    for _ in range(max_len):

        all_candidates = []

        for seq, score in sequences:

            # Stop expanding if EOS reached
            if seq[-1] == EOS_ID:
                all_candidates.append((seq, score))
                continue

            caption_tensor = torch.tensor(seq).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(clip_feat, caption_tensor)

            logits = output[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)

            top_log_probs, top_ids = log_probs.topk(beam_size)

            for i in range(beam_size):
                next_token = top_ids[0][i].item()
                new_seq = seq + [next_token]

                # Accumulate score (log probability)
                new_score = score + top_log_probs[0][i].item()

                all_candidates.append((new_seq, new_score))

        # Sort beams by score
        ordered = sorted(all_candidates, key=lambda x: x[1], reverse=True)
        sequences = ordered[:beam_size]

        # Stop early if all beams ended
        if all(seq[-1] == EOS_ID for seq, _ in sequences):
            break

    # Best sequence
    best_seq, best_score = sequences[0]

    # Apply length normalization
    best_score = best_score / (len(best_seq) ** length_penalty)

    return best_seq, best_score


# ----------------------------------------
# Clean Caption Decoder
# ----------------------------------------
def decode_ids(token_ids, idx2word):

    words = []

    for idx in token_ids:
        word = idx2word.get(idx, "")

        if word == "</s>":
            break

        if word in ["<s>", "<pad>"]:
            continue

        words.append(word)

    text = " ".join(words)

    # Remove consecutive duplicate words
    cleaned = []
    for word in text.split():
        if len(cleaned) == 0 or word != cleaned[-1]:
            cleaned.append(word)

    text = " ".join(cleaned)

    # Capitalize first letter
    if len(text) > 0:
        text = text[0].upper() + text[1:]

    # Add period
    if not text.endswith("."):
        text += "."

    return text


# ----------------------------------------
# Action Detection (NEW FEATURE)
# ----------------------------------------
def generate_detailed_description(caption):
    caption = caption.strip().capitalize()

    lines = []

    # Line 1
    lines.append(f"This image depicts {caption}.")

    # Line 2
    lines.append("The scene provides a clear visual understanding of the objects and subjects present.")

    # Line 3
    lines.append("It appears to represent a real-world or contextual situation with meaningful details.")

    # Line 4
    lines.append("Overall, the image conveys a natural and visually descriptive environment.")

    return lines