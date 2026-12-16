//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm

import (
	"context"
)

// EmbedPurpose type defines the possible embedding purposes.
type EmbedPurpose string

const (
	// EmbedPurposeRetrievalDocument is used to create a document based
	// embedding suitable for later retrieving.
	EmbedPurposeRetrievalDocument EmbedPurpose = "retrievel_document"
	// EmbedPurposeRetrievalQuery is used to created embedding suitable
	// for retrieving.
	EmbedPurposeRetrievalQuery EmbedPurpose = "retrievel_query"
)

// EmbedResponse defines the result of an embed call.
type EmbedResponse struct {
	// Embeddings contains the LLM generated embeddings.
	Embeddings [][]float32
	// Dimension is the actual vector length, or zero for an empty batch.
	Dimension int
	// ModelID identifies the returned model, or the requested model when
	// the provider does not supply an ID.
	ModelID ModelID
}

// EmptyEmbedResponse creates an empty [EmbedResponse] for the given model id.
func EmptyEmbedResponse(modelID ModelID) *EmbedResponse {
	return &EmbedResponse{Embeddings: [][]float32{}, ModelID: modelID}
}

// TextEmbedder defines the interface for a text embedding generator.
type TextEmbedder interface {
	// Provider gets the [Provider] of this instance.
	Provider() Provider
	// ModelID gets the model id used for this instance.
	ModelID() ModelID
	// Embed generates the embeddings for the given input.
	Embed(ctx context.Context, texts []string, purpose EmbedPurpose) (*EmbedResponse, error)
}
