-- |
-- Module      : GHC.IO.Encoding.Types
-- Description : base's text codec types
-- License     : BSD-3-Clause
--
-- A 'TextEncoding' makes decoders (bytes to characters) and encoders
-- (characters to bytes). Each is a 'BufferCodec': 'encode' converts as
-- much of its input buffer as fits in its output buffer and says why it
-- stopped ('CodingProgress'); 'recover' gets past an invalid sequence.
--
-- = Differences from base
--
-- base's 'TextEncoding' hides the codecs' state types existentially; here
-- a codec's state is @()@, which every codec bhc provides and os-string's
-- own codecs use.
module GHC.IO.Encoding.Types
  ( BufferCodec (..)
  , TextEncoding (..)
  , TextEncoder
  , TextDecoder
  , CodeBuffer
  , EncodeBuffer
  , DecodeBuffer
  , CodingProgress (..)
  ) where

import Data.Word (Word8)
import GHC.IO.Buffer (Buffer, CharBufElem)

-- | Why a codec step stopped.
data CodingProgress
  = -- | The input buffer was consumed (perhaps up to a partial sequence).
    InputUnderflow
  | -- | The output buffer is full.
    OutputUnderflow
  | -- | The input starts with a sequence that cannot be converted.
    InvalidSequence
  deriving (Eq, Show)

-- | One conversion step from a buffer of @from@ to a buffer of @to@.
type CodeBuffer from to = Buffer from -> Buffer to -> IO (CodingProgress, Buffer from, Buffer to)

-- | Bytes to characters.
type DecodeBuffer = CodeBuffer Word8 Char

-- | Characters to bytes.
type EncodeBuffer = CodeBuffer Char Word8

-- | A converter from @from@ to @to@ with state @state@.
data BufferCodec from to state = BufferCodec
  { encode :: CodeBuffer from to
  , recover :: Buffer from -> Buffer to -> IO (Buffer from, Buffer to)
  , close :: IO ()
  , getState :: IO state
  , setState :: state -> IO ()
  }

-- | A decoder.
type TextDecoder state = BufferCodec Word8 CharBufElem state

-- | An encoder.
type TextEncoder state = BufferCodec CharBufElem Word8 state

-- | A text encoding: its name and how to make its codecs.
data TextEncoding = TextEncoding
  { textEncodingName :: String
  , mkTextDecoder :: IO (TextDecoder ())
  , mkTextEncoder :: IO (TextEncoder ())
  }

instance Show TextEncoding where
  show = textEncodingName
