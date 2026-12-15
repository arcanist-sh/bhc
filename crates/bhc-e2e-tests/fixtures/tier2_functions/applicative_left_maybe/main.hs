-- `<*` in Maybe and Either: the first failure, else the first value.
main :: IO ()
main = do
  print (Just (5 :: Int) <* Just (2 :: Int))
  print (Just (5 :: Int) <* (Nothing :: Maybe Int))
  print ((Nothing :: Maybe Int) <* Just (2 :: Int))
  print (Right (1 :: Int) <* (Left "e" :: Either String Int))
  print ((Left "a" :: Either String Int) <* (Left "b" :: Either String Int))
  print (Right (1 :: Int) <* (Right 2 :: Either String Int))
  print ([1, 2 :: Int] <* "ab")
  print (Just 3 <* Just 'x', Just (1 :: Int) *> Just 'y')
