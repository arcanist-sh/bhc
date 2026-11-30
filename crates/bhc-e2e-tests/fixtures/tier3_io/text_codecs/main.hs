{-# LANGUAGE PatternSynonyms, TypeApplications #-}
-- GHC's text codecs (GHC.Foreign over GHC.IO.Encoding's UTF-8 and UTF-16),
-- a record pattern synonym and its selector, a type application filling a
-- signature's variables context first, and Data.Type.Coercion.
module Main where

import Control.Exception (Exception, SomeException, try)
import Data.Type.Coercion (Coercion (..), coerceWith, sym)
import qualified GHC.Foreign as GHC
import GHC.IO.Encoding (getFileSystemEncoding, mkTextEncoding, utf16le, utf8)

newtype Age = Age Int

pattern A :: Int -> Age
pattern A {years} <- Age years where
  A n = Age n

older :: Age -> Age
older (A n) = A (n + 1)

attempt :: Exception e => IO a -> IO (Either e a)
attempt = try

main :: IO ()
main = do
  let s = "héllo €𝄞"
  n8 <- GHC.withCStringLen utf8 s (\(_, n) -> return n)
  back8 <- GHC.withCStringLen utf8 s (GHC.peekCStringLen utf8)
  n16 <- GHC.withCStringLen utf16le s (\(_, n) -> return n)
  back16 <- GHC.withCStringLen utf16le s (GHC.peekCStringLen utf16le)
  print (n8, back8 == s, n16, back16 == s)
  fs <- getFileSystemEncoding
  e <- mkTextEncoding "UTF-16BE//IGNORE"
  print (show fs, show e)
  print (years (older (Age 41)))
  r <- attempt @SomeException (return (3 :: Int))
  print (either (const 0) id r)
  let c = Coercion :: Coercion Age Int
  print (coerceWith c (Age 7), years (coerceWith (sym c) 8))
