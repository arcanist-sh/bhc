{-# LANGUAGE OverloadedStrings #-}
-- Data.Text's end-anchored functions on OverloadedStrings literals.
import qualified Data.Text as T

main :: IO ()
main = do
  print (T.dropWhileEnd (== '!') "hi!!")
  print (T.takeWhileEnd (== '!') "hi!!")
  print (T.dropEnd 1 "abc", T.takeEnd 2 "abc", T.dropAround (== '!') "!a!")
  putStrLn (T.unpack (T.dropWhileEnd (== ' ') "trailing   "))
  print (T.length (T.takeWhileEnd (/= '/') "a/b/file.txt"))
