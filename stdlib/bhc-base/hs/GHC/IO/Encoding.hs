-- |
-- Module      : GHC.IO.Encoding
-- Description : Text encodings and the process's default ones
-- License     : BSD-3-Clause
--
-- base's text encodings ("GHC.IO.Encoding.Types") and the locale,
-- file-system and foreign encodings.
--
-- = Differences from base
--
-- The locale, file-system and foreign encodings are UTF-8 and cannot be
-- changed ('setLocaleEncoding' and the like do nothing). bhc's handles do
-- their own (UTF-8) text conversion; these encodings serve code that runs
-- codecs itself ("GHC.Foreign", os-string).
module GHC.IO.Encoding
  ( TextEncoding (..)
  , BufferCodec (..)
  , TextEncoder
  , TextDecoder
  , CodingProgress (..)
  , CodingFailureMode (..)
    -- * Encodings
  , utf8
  , utf8_bom
  , utf16
  , utf16le
  , utf16be
  , mkUTF8
  , mkTextEncoding
    -- * The process's encodings
  , getLocaleEncoding
  , getFileSystemEncoding
  , getForeignEncoding
  , setLocaleEncoding
  , setFileSystemEncoding
  , setForeignEncoding
  , initLocaleEncoding
  , initFileSystemEncoding
  , initForeignEncoding
  , argvEncoding
  ) where

import Data.Char (toUpper)
import GHC.IO.Encoding.Failure
import GHC.IO.Encoding.Types
import GHC.IO.Encoding.UTF16
import GHC.IO.Encoding.UTF8

-- | The locale's encoding: UTF-8.
getLocaleEncoding :: IO TextEncoding
getLocaleEncoding = return initLocaleEncoding

-- | The file-system encoding: UTF-8.
getFileSystemEncoding :: IO TextEncoding
getFileSystemEncoding = return initFileSystemEncoding

-- | The encoding of C strings: UTF-8.
getForeignEncoding :: IO TextEncoding
getForeignEncoding = return initForeignEncoding

-- | Does nothing: the locale encoding is UTF-8.
setLocaleEncoding :: TextEncoding -> IO ()
setLocaleEncoding _ = return ()

-- | Does nothing: the file-system encoding is UTF-8.
setFileSystemEncoding :: TextEncoding -> IO ()
setFileSystemEncoding _ = return ()

-- | Does nothing: the foreign encoding is UTF-8.
setForeignEncoding :: TextEncoding -> IO ()
setForeignEncoding _ = return ()

-- | UTF-8.
initLocaleEncoding :: TextEncoding
initLocaleEncoding = utf8

-- | UTF-8, keeping undecodable bytes as far as the codec can.
initFileSystemEncoding :: TextEncoding
initFileSystemEncoding = mkUTF8 RoundtripFailure

-- | UTF-8.
initForeignEncoding :: TextEncoding
initForeignEncoding = utf8

-- | The encoding of the program's arguments: the file-system encoding.
argvEncoding :: IO TextEncoding
argvEncoding = getFileSystemEncoding

-- | The encoding of the name (@UTF-8@, @UTF-16LE//IGNORE@, …).
mkTextEncoding :: String -> IO TextEncoding
mkTextEncoding name =
  case lookup (map toUpper (filter (/= '-') base)) table of
    Just mk -> return (mk mode)
    Nothing -> ioError (userError ("mkTextEncoding: unknown encoding: " ++ name))
  where
    (base, suffix) = break (== '/') name
    mode = case suffix of
      "//IGNORE" -> IgnoreCodingFailure
      "//TRANSLIT" -> TransliterateCodingFailure
      "//ROUNDTRIP" -> RoundtripFailure
      _ -> ErrorOnCodingFailure
    table =
      [ ("UTF8", mkUTF8)
      , ("UTF16", mkUTF16)
      , ("UTF16LE", mkUTF16le)
      , ("UTF16BE", mkUTF16be)
      ]
