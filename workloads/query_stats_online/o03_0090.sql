SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.Score=1 AND ph.CreationDate>='2014-09-10 20:32:48'::timestamp AND ph.PostHistoryTypeId=5;
