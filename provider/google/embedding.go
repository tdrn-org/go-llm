//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package google

import (
	"context"
	"fmt"

	"github.com/tdrn-org/go-llm"
	"github.com/tdrn-org/go-llm/internal/embedding"
	"google.golang.org/genai"
)

var embedPurposeMap map[llm.EmbedPurpose]string = map[llm.EmbedPurpose]string{
	llm.EmbedPurposeRetrievalDocument: "RETRIEVAL_DOCUMENT",
	llm.EmbedPurposeRetrievalQuery:    "RETRIEVAL_QUERY",
}

// See [llm.Provider.NewTextEmbedder]
func (p *Provider) NewTextEmbedder(model string, dimension int) llm.TextEmbedder {
	return &textEmbedder{provider: p, model: model, dimension: int32(dimension)}
}

type textEmbedder struct {
	provider  *Provider
	model     string
	dimension int32
}

// See [llm.TextEmbedder.Provider]
func (te *textEmbedder) Provider() llm.Provider {
	return te.provider
}

// See [llm.TextEmbedder.ModelID]
func (te *textEmbedder) ModelID() llm.ModelID {
	return newModelID(te.model)
}

// See [llm.TextEmbedder.Embed]
func (te *textEmbedder) Embed(ctx context.Context, texts []string, purpose llm.EmbedPurpose) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		return llm.EmptyEmbedResponse(newModelID(te.model)), nil
	}
	contents := make([]*genai.Content, 0, len(texts))
	for _, text := range texts {
		contents = append(contents, genai.NewContentFromText(text, genai.RoleUser))
	}
	var outputDimensionality *int32
	if te.dimension > 0 {
		outputDimensionality = &te.dimension
	}
	rsp, err := te.provider.client.Models.EmbedContent(ctx, te.model, contents, &genai.EmbedContentConfig{
		TaskType:             embedPurposeMap[purpose],
		OutputDimensionality: outputDimensionality,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via Google GenAI provider (cause: %w)", err)
	}
	if len(texts) != len(rsp.Embeddings) {
		return nil, llm.ErrEmbeddingCountMismatch
	}
	embeddings := make([][]float32, len(rsp.Embeddings))
	for i, item := range rsp.Embeddings {
		if item != nil {
			embeddings[i] = item.Values
		}
	}
	dimension, err := embedding.Dimension(embeddings)
	if err != nil {
		return nil, fmt.Errorf("invalid Google GenAI embedding response: %w", err)
	}
	return &llm.EmbedResponse{Embeddings: embeddings, Dimension: dimension, ModelID: te.ModelID()}, nil
}
