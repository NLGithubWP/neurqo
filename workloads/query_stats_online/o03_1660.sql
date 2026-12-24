SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.CreationDate>='2014-02-26 23:33:06'::timestamp AND c.Score=2 AND ph.PostHistoryTypeId=14;
