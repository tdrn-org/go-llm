//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

// Package llm provides types and functions to access LLM functions
// via different providers.
package llm

import "errors"

// ErrMissingAPIKey indicates a missing API key.
var ErrMissingAPIKey error = errors.New("missing API key")

// ErrEmbeddingCountMismatch indicates a mismatch between the requested and
// the received number of embeddings.
var ErrEmbeddingCountMismatch error = errors.New("embedding count mismatch")
