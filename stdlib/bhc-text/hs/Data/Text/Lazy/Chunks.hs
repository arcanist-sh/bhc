-- |
-- Module      : Data.Text.Lazy.Chunks
-- Description : Folds over a lazy Text's chunks
-- License     : BSD-3-Clause
--
-- text's 'foldrChunks' and 'foldlChunks' for "Data.Text.Lazy". An import
-- of @Data.Text.Lazy@ also imports these (the companion imports of
-- @bhc-lower@).
module Data.Text.Lazy.Chunks
  ( foldrChunks
  , foldlChunks
  ) where

import qualified Data.List as List
import Data.Text (Text)
import qualified Data.Text.Lazy as TL

-- | The chunks folded from the right.
foldrChunks :: (Text -> a -> a) -> a -> TL.Text -> a
foldrChunks f z t = List.foldr f z (TL.toChunks t)

-- | The chunks folded from the left, the accumulator forced at each step.
foldlChunks :: (a -> Text -> a) -> a -> TL.Text -> a
foldlChunks f z t = List.foldl' f z (TL.toChunks t)
