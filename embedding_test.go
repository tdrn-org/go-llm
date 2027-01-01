//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm_test

import (
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tdrn-org/go-llm"
)

func TestOllamaServerEmbedder(t *testing.T) {
	provider := newOllamaServerProvider(t)
	testTextEmbedder(t, provider, "nomic-embed-text", 768)
}

func TestGoogleEmbedder(t *testing.T) {
	provider := newGoogleProvider(t)
	testTextEmbedder(t, provider, "models/gemini-embedding-001", 3072)
}

func testTextEmbedder(t *testing.T, provider llm.Provider, model string, dimension int) {
	if model == "" {
		return
	}
	embedder := provider.NewTextEmbedder(model, dimension)
	embedding, err := embedder.Embed(t.Context(), []string{t.Name()}, llm.EmbedPurposeRetrievalDocument)
	require.NoError(t, err)
	require.Len(t, embedding.Embeddings, 1)
	if dimension > 0 {
		require.Len(t, embedding.Embeddings[0], dimension)
	}
}
