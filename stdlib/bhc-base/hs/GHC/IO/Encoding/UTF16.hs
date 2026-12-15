{-# LANGUAGE BangPatterns #-}
-- |
-- Module      : GHC.IO.Encoding.UTF16
-- Description : The UTF-16 codecs
-- License     : BSD-3-Clause
--
-- base's UTF-16 'TextEncoding's: little-endian, big-endian, and 'utf16'
-- (here big-endian without a byte-order mark).
module GHC.IO.Encoding.UTF16
  ( utf16
  , mkUTF16
  , utf16le
  , mkUTF16le
  , utf16be
  , mkUTF16be
  ) where

import Data.Bits ((.&.), (.|.), shiftL, shiftR)
import Data.Word (Word8)
import GHC.IO.Buffer
import GHC.IO.Encoding.Failure
import GHC.IO.Encoding.Types

-- | UTF-16 (big-endian), failing on invalid input.
utf16 :: TextEncoding
utf16 = mkUTF16 ErrorOnCodingFailure

-- | UTF-16 (big-endian) with the given failure mode.
mkUTF16 :: CodingFailureMode -> TextEncoding
mkUTF16 cfm = (mkUTF16be cfm) {textEncodingName = "UTF-16"}

-- | UTF-16LE, failing on invalid input.
utf16le :: TextEncoding
utf16le = mkUTF16le ErrorOnCodingFailure

-- | UTF-16LE with the given failure mode.
mkUTF16le :: CodingFailureMode -> TextEncoding
mkUTF16le = mkUTF16With "UTF16-LE" True

-- | UTF-16BE, failing on invalid input.
utf16be :: TextEncoding
utf16be = mkUTF16be ErrorOnCodingFailure

-- | UTF-16BE with the given failure mode.
mkUTF16be :: CodingFailureMode -> TextEncoding
mkUTF16be = mkUTF16With "UTF-16BE" False

-- | A UTF-16 codec named @name@. As in GHC 9.8, no encoding's name carries
-- its failure mode (@mkTextEncoding "UTF-16BE//IGNORE"@ is @UTF-16BE@), and
-- little-endian UTF-16 is named @UTF16-LE@.
mkUTF16With :: String -> Bool -> CodingFailureMode -> TextEncoding
mkUTF16With name little cfm =
  TextEncoding
    { textEncodingName = name
    , mkTextDecoder = return (codec (decode16 little) (recoverDecode cfm))
    , mkTextEncoder = return (codec (encode16 little) (recoverEncode cfm))
    }

codec :: CodeBuffer from to -> (Buffer from -> Buffer to -> IO (Buffer from, Buffer to)) -> BufferCodec from to ()
codec step rec =
  BufferCodec
    { encode = step
    , recover = rec
    , close = return ()
    , getState = return ()
    , setState = const (return ())
    }

finish :: CodingProgress -> Buffer a -> Int -> Buffer b -> Int -> IO (CodingProgress, Buffer a, Buffer b)
finish why input ir output ow = return (why, bufferAdjustL ir input, output {bufR = ow})

decode16 :: Bool -> DecodeBuffer
decode16 little input output = loop (bufL input) (bufR output)
  where
    iraw = bufRaw input
    iw = bufR input
    oraw = bufRaw output
    os = bufSize output
    unit i = do
      a <- readWord8Buf iraw i
      b <- readWord8Buf iraw (i + 1)
      let (lo, hi) = if little then (a, b) else (b, a)
      return ((fromIntegral hi `shiftL` 8) .|. fromIntegral lo :: Int)
    loop !ir !ow
      | ow >= os = finish OutputUnderflow input ir output ow
      | ir + 2 > iw = finish InputUnderflow input ir output ow
      | otherwise = do
          u <- unit ir
          if u < 0xD800 || u > 0xDFFF
            then do
              ow' <- writeCharBuf oraw ow (toEnum u)
              loop (ir + 2) ow'
            else
              if u > 0xDBFF
                then finish InvalidSequence input ir output ow
                else
                  if ir + 4 > iw
                    then finish InputUnderflow input ir output ow
                    else do
                      v <- unit (ir + 2)
                      if v < 0xDC00 || v > 0xDFFF
                        then finish InvalidSequence input ir output ow
                        else do
                          let n = 0x10000 + ((u - 0xD800) `shiftL` 10) + (v - 0xDC00)
                          ow' <- writeCharBuf oraw ow (toEnum n)
                          loop (ir + 4) ow'

encode16 :: Bool -> EncodeBuffer
encode16 little input output = loop (bufL input) (bufR output)
  where
    iraw = bufRaw input
    iw = bufR input
    oraw = bufRaw output
    os = bufSize output
    put i u = do
      let lo = fromIntegral (u .&. 0xFF) :: Word8
          hi = fromIntegral (u `shiftR` 8) :: Word8
      writeWord8Buf oraw i (if little then lo else hi)
      writeWord8Buf oraw (i + 1) (if little then hi else lo)
    loop !ir !ow
      | ir >= iw = finish InputUnderflow input ir output ow
      | otherwise = do
          (c, ir') <- readCharBuf iraw ir
          let n = fromEnum c
          if isSurrogate c
            then finish InvalidSequence input ir output ow
            else
              if n < 0x10000
                then
                  if ow + 2 > os
                    then finish OutputUnderflow input ir output ow
                    else put ow n >> loop ir' (ow + 2)
                else
                  if ow + 4 > os
                    then finish OutputUnderflow input ir output ow
                    else do
                      let m = n - 0x10000
                      put ow (0xD800 + (m `shiftR` 10))
                      put (ow + 2) (0xDC00 + (m .&. 0x3FF))
                      loop ir' (ow + 4)
