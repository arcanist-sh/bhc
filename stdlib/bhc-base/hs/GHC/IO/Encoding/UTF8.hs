{-# LANGUAGE BangPatterns #-}
-- |
-- Module      : GHC.IO.Encoding.UTF8
-- Description : The UTF-8 codec
-- License     : BSD-3-Clause
--
-- base's UTF-8 'TextEncoding'. Decoding rejects overlong forms, surrogates
-- and code points above U+10FFFF as invalid sequences.
module GHC.IO.Encoding.UTF8
  ( utf8
  , mkUTF8
  , utf8_bom
  , mkUTF8_bom
  ) where

import Data.Bits ((.&.), (.|.), shiftL, shiftR)
import Data.Word (Word8)
import GHC.IO.Buffer
import GHC.IO.Encoding.Failure
import GHC.IO.Encoding.Types

-- | UTF-8, failing on invalid input.
utf8 :: TextEncoding
utf8 = mkUTF8 ErrorOnCodingFailure

-- | UTF-8 with the given failure mode.
mkUTF8 :: CodingFailureMode -> TextEncoding
mkUTF8 cfm =
  TextEncoding
    { textEncodingName = "UTF-8" ++ codingFailureModeSuffix cfm
    , mkTextDecoder = return (codec utf8Decode (recoverDecode cfm))
    , mkTextEncoder = return (codec utf8Encode (recoverEncode cfm))
    }

-- | UTF-8 with a byte-order mark (here: written never, skipped never).
utf8_bom :: TextEncoding
utf8_bom = mkUTF8_bom ErrorOnCodingFailure

-- | 'utf8_bom' with the given failure mode.
mkUTF8_bom :: CodingFailureMode -> TextEncoding
mkUTF8_bom cfm = (mkUTF8 cfm) {textEncodingName = "UTF-8BOM" ++ codingFailureModeSuffix cfm}

codec :: CodeBuffer from to -> (Buffer from -> Buffer to -> IO (Buffer from, Buffer to)) -> BufferCodec from to ()
codec step rec =
  BufferCodec
    { encode = step
    , recover = rec
    , close = return ()
    , getState = return ()
    , setState = const (return ())
    }

-- The input buffer after reading up to @ir@, the output after writing up to @ow@.
finish :: CodingProgress -> Buffer a -> Int -> Buffer b -> Int -> IO (CodingProgress, Buffer a, Buffer b)
finish why input ir output ow = return (why, bufferAdjustL ir input, output {bufR = ow})

utf8Decode :: DecodeBuffer
utf8Decode input output = loop (bufL input) (bufR output)
  where
    iraw = bufRaw input
    iw = bufR input
    oraw = bufRaw output
    os = bufSize output
    byte i = fmap fromIntegral (readWord8Buf iraw i) :: IO Int
    cont b = b .&. 0xC0 == 0x80
    loop !ir !ow
      | ow >= os = finish OutputUnderflow input ir output ow
      | ir >= iw = finish InputUnderflow input ir output ow
      | otherwise = do
          c0 <- byte ir
          let need
                | c0 < 0x80 = 1
                | c0 >= 0xC2 && c0 < 0xE0 = 2
                | c0 >= 0xE0 && c0 < 0xF0 = 3
                | c0 >= 0xF0 && c0 < 0xF5 = 4
                | otherwise = 0 :: Int
          if need == 0
            then finish InvalidSequence input ir output ow
            else
              if ir + need > iw
                then finish InputUnderflow input ir output ow
                else do
                  rest <- mapM (\k -> byte (ir + k)) [1 .. need - 1]
                  if not (all cont rest)
                    then finish InvalidSequence input ir output ow
                    else do
                      let payload = foldl (\acc b -> (acc `shiftL` 6) .|. (b .&. 0x3F)) 0 rest
                          n = case need of
                            1 -> c0
                            2 -> ((c0 .&. 0x1F) `shiftL` 6) .|. payload
                            3 -> ((c0 .&. 0x0F) `shiftL` 12) .|. payload
                            _ -> ((c0 .&. 0x07) `shiftL` 18) .|. payload
                          ok =
                            case need of
                              3 -> n >= 0x800 && (n < 0xD800 || n > 0xDFFF)
                              4 -> n >= 0x10000 && n <= 0x10FFFF
                              _ -> True
                      if not ok
                        then finish InvalidSequence input ir output ow
                        else do
                          ow' <- writeCharBuf oraw ow (toEnum n)
                          loop (ir + need) ow'

utf8Encode :: EncodeBuffer
utf8Encode input output = loop (bufL input) (bufR output)
  where
    iraw = bufRaw input
    iw = bufR input
    oraw = bufRaw output
    os = bufSize output
    put i b = writeWord8Buf oraw i (fromIntegral b :: Word8)
    loop !ir !ow
      | ir >= iw = finish InputUnderflow input ir output ow
      | otherwise = do
          (c, ir') <- readCharBuf iraw ir
          let n = fromEnum c
              bytes
                | n < 0x80 = [n]
                | n < 0x800 = [0xC0 .|. (n `shiftR` 6), 0x80 .|. (n .&. 0x3F)]
                | n < 0x10000 =
                    [0xE0 .|. (n `shiftR` 12), 0x80 .|. ((n `shiftR` 6) .&. 0x3F), 0x80 .|. (n .&. 0x3F)]
                | otherwise =
                    [ 0xF0 .|. (n `shiftR` 18)
                    , 0x80 .|. ((n `shiftR` 12) .&. 0x3F)
                    , 0x80 .|. ((n `shiftR` 6) .&. 0x3F)
                    , 0x80 .|. (n .&. 0x3F)
                    ]
              len = length bytes
          if isSurrogate c
            then finish InvalidSequence input ir output ow
            else
              if ow + len > os
                then finish OutputUnderflow input ir output ow
                else do
                  mapM_ (\(k, b) -> put (ow + k) b) (zip [0 ..] bytes)
                  loop ir' (ow + len)
