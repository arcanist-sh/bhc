-- |
-- Module      : Data.ByteString.Builder.Extra
-- Description : Host-order encodings and buffer control for Builders
-- License     : BSD-3-Clause
--
-- Part of BHC's bytestring support. BHC's 'Builder' has no buffer to
-- flush, so 'flush' adds nothing.
module Data.ByteString.Builder.Extra
  ( flush
  , wordHost
  , word16Host
  , word32Host
  , word64Host
  , intHost
  , int16Host
  , int32Host
  , int64Host
  , floatHost
  , doubleHost
  ) where

import Data.ByteString.Builder (Builder)
import qualified Data.ByteString.Builder as B
import Data.Int
import Data.Word

flush :: Builder
flush = B.empty

wordHost :: Word -> Builder
wordHost w = B.word64Host (fromIntegral w)

word16Host :: Word16 -> Builder
word16Host = B.word16Host

word32Host :: Word32 -> Builder
word32Host = B.word32Host

word64Host :: Word64 -> Builder
word64Host = B.word64Host

intHost :: Int -> Builder
intHost i = B.int64Host (fromIntegral i)

int16Host :: Int16 -> Builder
int16Host = B.int16Host

int32Host :: Int32 -> Builder
int32Host = B.int32Host

int64Host :: Int64 -> Builder
int64Host = B.int64Host

floatHost :: Float -> Builder
floatHost = B.floatHost

doubleHost :: Double -> Builder
doubleHost = B.doubleHost
