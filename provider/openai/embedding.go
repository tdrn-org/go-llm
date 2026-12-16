//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package openai

import (
	"context"
	"fmt"

	"github.com/sashabaranov/go-openai"
	"github.com/tdrn-org/go-llm"
	"github.com/tdrn-org/go-llm/internal/embedding"
)

// See [llm.Provider.NewTextEmbedder]
func (p *Provider) NewTextEmbedder(model string, dimension int) llm.TextEmbedder {
	return &textEmbedder{provider: p, model: model, dimension: dimension}
}

type textEmbedder struct {
	provider  *Provider
	model     string
	dimension int
}

// See [llm.TextEmbedder.Provider]
func (te *textEmbedder) Provider() llm.Provider {
	return te.provider
}

// See [llm.TextEmbedder.ModelID]
func (te *textEmbedder) ModelID() llm.ModelID {
	return llm.ModelID{ProviderName: ProviderNameOpenAI, ID: te.model}
}

// See [llm.TextEmbedder.Embed]
func (te *textEmbedder) Embed(ctx context.Context, texts []string, _ llm.EmbedPurpose) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		return llm.EmptyEmbedResponse(newModelID(te.model)), nil
	}
	rsp, err := te.provider.client.CreateEmbeddings(ctx, openai.EmbeddingRequest{
		Input:      texts,
		Model:      openai.EmbeddingModel(te.model),
		Dimensions: te.dimension,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via OpenAI provider (cause: %w)", err)
	}
	if len(texts) != len(rsp.Data) {
		return nil, llm.ErrEmbeddingCountMismatch
	}
	embeddings := make([][]float32, len(rsp.Data))
	seen := make([]bool, len(rsp.Data))
	for _, item := range rsp.Data {
		if item.Index < 0 || item.Index >= len(embeddings) || seen[item.Index] {
			return nil, fmt.Errorf("OpenAI returned an invalid or duplicate embedding index %d", item.Index)
		}
		seen[item.Index] = true
		embeddings[item.Index] = item.Embedding
	}
	dimension, err := embedding.Dimension(embeddings)
	if err != nil {
		return nil, fmt.Errorf("invalid OpenAI embedding response: %w", err)
	}
	modelID := te.ModelID()
	if rsp.Model != "" {
		modelID = newModelID(string(rsp.Model))
	}
	return &llm.EmbedResponse{Embeddings: embeddings, Dimension: dimension, ModelID: modelID}, nil
}
