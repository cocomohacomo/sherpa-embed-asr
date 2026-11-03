"""Diagnostic evaluations (``python -m sherpa_embed_asr.eval <command>``).

They answer "where do the errors come from" rather than "how many":

=============  ===========================================================
consistency    meeting set: finals mixing two reference speakers, labels
               that disagree with the turn their text lies in, zero-text
               pieces, speakers that never get a final
boundaries     ReazonSpeech sessions: text doubled across piece boundaries
               (speaker change / early / turn commit / VAD), empty sides,
               zero-text pieces
errors         CER errors of ``corpus run --dump`` by kind (deletion,
               insertion, same / near / different reading)
speakers       speaker separability of embedding models on a labelled clip
               set (d', clustering accuracy; raw vs session-centred)
=============  ===========================================================
"""
