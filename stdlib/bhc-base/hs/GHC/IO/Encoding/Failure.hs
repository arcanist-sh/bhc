-- |
-- Module      : GHC.IO.Encoding.Failure
-- Description : What a codec does with input it cannot convert
-- License     : BSD-3-Clause
--
-- base's coding-failure modes and the 'recover' functions codecs use.
--
-- = Differences from base
--
-- 'RoundtripFailure' is treated as 'TransliterateCodingFailure': bhc has no
-- lone-surrogate escapes in its 'Char'. os-string, which needs round trips,
-- brings its own codecs.
module GHC.IO.Encoding.Failure
  ( CodingFailureMode (..)
  , codingFailureModeSuffix
  , isSurrogate
  , recoverDecode
  , recoverEncode
  ) where

import Data.Word (Word8)
import GHC.IO.Buffer

-- | What to do on input a codec cannot convert.
data CodingFailureMode
  = -- | Throw an error.
    ErrorOnCodingFailure
  | -- | Skip the offending input.
    IgnoreCodingFailure
  | -- | Replace it ('\xFFFD' when decoding, @?@ when encoding).
    TransliterateCodingFailure
  | -- | Keep it so it can be encoded back (here: as 'TransliterateCodingFailure').
    RoundtripFailure
  deriving (Eq, Show)

-- | The suffix of an encoding's name that selects the mode (@//IGNORE@, …).
codingFailureModeSuffix :: CodingFailureMode -> String
codingFailureModeSuffix ErrorOnCodingFailure = ""
codingFailureModeSuffix IgnoreCodingFailure = "//IGNORE"
codingFailureModeSuffix TransliterateCodingFailure = "//TRANSLIT"
codingFailureModeSuffix RoundtripFailure = "//ROUNDTRIP"

-- | Whether the code point is a UTF-16 surrogate.
isSurrogate :: Char -> Bool
isSurrogate c = let n = fromEnum c in n >= 0xD800 && n <= 0xDFFF

-- | Get past the invalid byte at the input's read end.
recoverDecode :: CodingFailureMode -> Buffer Word8 -> Buffer Char -> IO (Buffer Word8, Buffer Char)
recoverDecode mode input output = case mode of
  ErrorOnCodingFailure -> errorWithoutStackTrace "recoverDecode: invalid byte sequence"
  IgnoreCodingFailure -> return (bufferRemove 1 input, output)
  _ -> do
    ow <- writeCharBuf (bufRaw output) (bufR output) '\xFFFD'
    return (bufferRemove 1 input, output {bufR = ow})

-- | Get past the unencodable character at the input's read end.
recoverEncode :: CodingFailureMode -> Buffer Char -> Buffer Word8 -> IO (Buffer Char, Buffer Word8)
recoverEncode mode input output = case mode of
  ErrorOnCodingFailure -> errorWithoutStackTrace "recoverEncode: invalid character"
  IgnoreCodingFailure -> do
    (_, ir) <- readCharBuf (bufRaw input) (bufL input)
    return (bufferAdjustL ir input, output)
  _ -> do
    (_, ir) <- readCharBuf (bufRaw input) (bufL input)
    writeWord8Buf (bufRaw output) (bufR output) 63
    return (bufferAdjustL ir input, output {bufR = bufR output + 1})
